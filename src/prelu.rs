//! Fused PReLU for tract.
//!
//! tract-onnx expands ONNX `PRelu` into three graph nodes (`x * slope`, `x > 0`, select), each
//! a full pass over the tensor with its own allocation. SFace has 27 PReLUs, so that costs
//! ~5 ms of its ~22 ms on Linux/ARM. This single op computes the same expression in one
//! in-place pass:
//!
//! ```text
//! y = if x > 0 { x } else { x * slope }
//! ```
//!
//! The predicate and the multiplication are exactly the ones in tract's expansion, so the
//! output is bit-identical (also for `x == 0` and the sign of zero).

use tract_onnx::prelude::*;
use tract_onnx::tract_hir::internal::*;
use tract_onnx::tract_hir::tract_core::ops::change_axes::AxisChangeConsequence;

/// `tract_onnx::onnx()` with `PRelu` mapped to [`FusedPrelu`].
pub fn onnx() -> tract_onnx::Onnx {
    let mut onnx = tract_onnx::onnx();
    onnx.op_register.insert("PRelu", |_, _| Ok((expand(PreluExpansion), vec![])));
    onnx
}

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct PreluExpansion;

impl Expansion for PreluExpansion {
    fn name(&self) -> StaticName {
        "PreluExpansion".into()
    }

    fn rules<'r, 'p: 'r, 's: 'r>(
        &'s self,
        s: &mut Solver<'r>,
        inputs: &'p [TensorProxy],
        outputs: &'p [TensorProxy],
    ) -> InferenceResult {
        check_input_arity(inputs, 2)?;
        check_output_arity(outputs, 1)?;
        s.equals(&inputs[0].datum_type, &outputs[0].datum_type)?;
        s.equals(&inputs[0].shape, &outputs[0].shape)?;
        Ok(())
    }

    fn wire(&self, name: &str, model: &mut TypedModel, inputs: &[OutletId]) -> TractResult<TVec<OutletId>> {
        let x = inputs[0];
        let mut slope = inputs[1];
        // Same rank as x (numpy-style left padding), like tract's own expansion.
        let rank = model.outlet_fact(x)?.rank();
        while model.outlet_fact(slope)?.rank() < rank {
            let r = model.outlet_fact(slope)?.rank();
            slope = model.wire_node(format!("{name}.add-axis-{r}"), AxisOp::Add(0), &[slope])?[0];
        }
        model.wire_node(name, FusedPrelu, &[x, slope])
    }
}

#[derive(Debug, Clone, Default, Hash, PartialEq, Eq)]
pub struct FusedPrelu;

impl Op for FusedPrelu {
    fn name(&self) -> StaticName {
        "FusedPrelu".into()
    }

    op_as_typed_op!();
}

impl EvalOp for FusedPrelu {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (x, slope) = args_2!(inputs);
        ensure!(x.datum_type() == f32::datum_type(), "FusedPrelu: f32 only");
        let mut x = x.into_tensor();
        let shape: TVec<usize> = x.shape().into();
        let slope = slope.cast_to::<f32>()?;
        let sshape = slope.shape();
        let s = slope.try_as_plain_ram()?.as_slice::<f32>()?.to_vec();
        ensure!(sshape.len() == shape.len(), "FusedPrelu: rank mismatch");
        let mut view = x.try_as_plain_ram_mut()?;
        let data = view.as_slice_mut::<f32>()?;

        // Branch-free select so LLVM vectorises it (same value as the branchy form).
        #[inline(always)]
        fn f(v: &mut f32, a: f32) {
            let x = *v;
            *v = if x > 0.0 { x } else { x * a };
        }

        // Slope varies along at most one axis (per-channel) -> contiguous runs share a value.
        let varying: Vec<usize> = (0..shape.len()).filter(|&i| sshape[i] != 1).collect();
        match varying.as_slice() {
            [] => data.iter_mut().for_each(|v| f(v, s[0])),
            [k] if sshape[*k] == shape[*k] => {
                let channels = shape[*k];
                let inner: usize = shape[k + 1..].iter().product();
                if inner == 1 {
                    for chunk in data.chunks_exact_mut(channels) {
                        chunk.iter_mut().zip(&s).for_each(|(v, a)| f(v, *a));
                    }
                } else {
                    for (i, run) in data.chunks_exact_mut(inner).enumerate() {
                        let a = s[i % channels];
                        for v in run.iter_mut() {
                            f(v, a);
                        }
                    }
                }
            }
            _ => {
                // General broadcasting (not hit by SFace): index slope per element.
                let mut sstrides = vec![0usize; shape.len()];
                let mut acc = 1;
                for i in (0..shape.len()).rev() {
                    sstrides[i] = if sshape[i] == 1 { 0 } else { acc };
                    acc *= sshape[i];
                }
                let mut idx = vec![0usize; shape.len()];
                for v in data.iter_mut() {
                    let off: usize = idx.iter().zip(&sstrides).map(|(i, st)| i * st).sum();
                    f(v, s[off]);
                    for d in (0..shape.len()).rev() {
                        idx[d] += 1;
                        if idx[d] < shape[d] {
                            break;
                        }
                        idx[d] = 0;
                    }
                }
            }
        }
        Ok(tvec!(x.into_tvalue()))
    }
}

impl TypedOp for FusedPrelu {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(inputs[0].without_value()))
    }

    fn axes_mapping(&self, inputs: &[&TypedFact], outputs: &[&TypedFact]) -> TractResult<AxesMapping> {
        AxesMapping::natural(inputs, outputs)
    }

    fn change_axes(
        &self,
        model: &TypedModel,
        node: &TypedNode,
        _io: InOut,
        change: &AxisOp,
    ) -> TractResult<Option<AxisChangeConsequence>> {
        // Element-wise with same-rank broadcasting: any layout change applies to both inputs.
        if let AxisOp::Rm(rm) = change {
            let (inputs, _) = model.node_facts(node.id)?;
            if !inputs[0].shape[*rm].is_one() || !inputs[1].shape[*rm].is_one() {
                return Ok(None);
            }
        }
        Ok(Some(AxisChangeConsequence::new(model, node, None, change)))
    }

    as_op!();
}
