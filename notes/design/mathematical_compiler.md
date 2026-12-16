# Generalizing Jact's Mathematical Compiler

## Primary objective

Develop a general-purpose mathematical optimization layer for Jact's pointwise functions.

The compiler must discover and exploit computational structure automatically, independently of the statistical interpretation of a function. Users should write natural mathematical expressions without manually decomposing them into computationally convenient components.

**Do not design the compiler around specific statistical model families or particular functional forms.**

GLMs, GAMs, log-link models, XGBoost ensembles, neural networks, interpolated tables and spline models are workloads used to validate the compiler. They are not separate optimization architectures.

## 1. Operate on mathematical computation graphs

The compiler should operate on traced mathematical expressions, primarily through Jaxpr and an appropriate internal representation.

Every intermediate expression should be analyzed with respect to its:

- Computational dependencies.
- Runtime parameter dependencies.
- Shape and dtype.
- Computational cost.
- Consumers and reuse opportunities.
- Applicable numerical sampling domains.
- Potential execution and storage requirements.

The compiler should not need to know whether an expression originates from a GLM, a GAM, a fitted tree, a neural network or handwritten mathematics.

Two equivalent computational structures should benefit from the same optimization mechanisms regardless of their statistical interpretation.

## 2. Discover dependencies at the subexpression level

Track dependencies on policy (P), projection time (T) and state duration (D) for every intermediate expression.

Support all eight dependency classes:

- Global.
- P.
- T.
- D.
- PT.
- PD.
- TD.
- PTD.

Additionally, track dependencies on individual runtime parameters and input leaves.

Dependency analysis must be transitive and should progressively extend through nested Jaxpr programs.

Do not restrict preparation to predefined combinations such as an attained-age effect, a duration effect and a policy risk score. These are merely instances of the general dependency structure.

## 3. Extract arbitrary reusable subexpressions

The compiler must be capable of extracting computationally valuable subexpressions from anywhere within a traced function.

For example:

```python
@pointwise
def intensity(t, d, *, age, features, parameters):
    a = complicated_function(age + t, parameters)
    b = another_function(d, features, parameters)
    c = predictor(features, parameters)

    return nonlinear_function(a, b, c)
```

The compiler should automatically discover that:

- `a` depends on policy and time.
- `b` depends on policy and duration.
- `c` depends only on policy.
- The final expression may depend on all three axes.

This analysis must work regardless of the nature of the functions involved.

The final expression does not have to be additive, multiplicative, a log-link or any other recognized statistical structure.

The compiler should identify candidate partitions that separate reusable expressions from the residual computation, preserving the original mathematical semantics.

## 4. Generalize algebraic transformations

Algebraic optimization is desirable, but transformations should be expressed as general mathematical rules rather than bespoke statistical optimizations.

Examples include:

- Common subexpression elimination.
- Constant folding.
- Dead-code elimination.
- Dependency-aware grouping of associative operations.
- Factorization of shared expressions.
- Elimination of redundant computations.
- Simplification of broadcasts, indexing and reductions.
- Loop-invariant code motion.
- Discovery of separable computations.

For example, grouping terms in an additive expression by dependency class should work for any suitable sum, not just the linear predictor of a GLM or the output of a tree ensemble.

Likewise, an exponential transformation, if implemented, should be a general graph rewrite applicable wherever its mathematical and numerical preconditions hold. It should not be implemented as a special log-link optimization pipeline.

All transformations must respect an explicit floating-point numerical policy. Mathematical equivalence over real numbers does not necessarily imply equivalent floating-point behavior.

**Algebraic transformations should enhance the general compiler, not replace general dependency analysis and subexpression extraction.**

## 5. Analyze nested mathematical programs

Function boundaries should not unnecessarily prevent optimization.

Progressively support dependency analysis and optimization through:

- Nested JIT-compiled functions.
- Pure conditional branches.
- Fixed-size loops and scans.
- Grouped predictors.
- Vector-valued intermediate expressions.
- PyTree-valued intermediate expressions.
- Mathematical functions supplied by external libraries.

Do not indiscriminately inline every nested computation. Preserve useful program boundaries when appropriate, while propagating sufficient information to discover reusable internal expressions.

When an operation cannot be analyzed safely, treat it conservatively as an opaque computation rather than inventing unsupported assumptions about its structure.

## 6. Share computations across the entire model

Optimization should not be limited to individual callbacks.

Construct a shared computational representation across all relevant:

- Transition intensities.
- Payment functions.
- Derived fields.
- Grouped predictors.
- Event functions.
- Query weights.

Identical pure expressions with compatible inputs and sampling contexts should be eligible for shared evaluation.

Named derived fields should remain useful for expressing domain concepts, but users must not be required to declare derived fields merely to achieve computational reuse.

The compiler should discover implicit shared computations automatically.

## 7. Optimize mathematical evaluation domains

The mathematical evaluation domain should be independent of the numerical probability grid.

A function may depend on duration while producing identical results across large groups of duration cells. The compiler should be able to exploit this when it can establish equivalence.

Potential general mechanisms include:

- Piecewise-constant expression analysis.
- Partitioning based on comparison predicates.
- Representative evaluation points.
- Repeated input or expression equivalence.
- Exact separable and low-rank representations.

A tree ensemble with duration-dependent splits is an excellent validation workload, but the optimization should not require knowledge that the function represents a tree ensemble.

Distinguish exact mathematical evaluation compression from approximate probability compression. Do not silently introduce approximations.

## 8. Make the compiler sampling-aware

Jact's numerical methods evaluate mathematical functions in several distinct contexts, including regular duration cells, exact initial points, arrivals, chained transitions, event clocks, cutoffs and compressed tails.

The compiler must understand these contexts and incorporate them into dependency analysis, preparation and expression sharing.

For example, a duration-only function evaluated at an exact initial duration plus elapsed time can become policy-time dependent.

Reuse is valid only when both the mathematical expression and its sampling context are compatible.

## 9. Separate mathematical analysis from physical execution

This separation is fundamental.

The mathematical compiler should determine:

- What computations exist.
- What they depend on.
- Which computations can be shared.
- Which transformations are valid.
- Which subexpressions are candidates for preparation.
- Which execution partitions are possible.

The physical optimizer should determine:

- Whether a candidate expression should actually be prepared.
- Whether recomputation is preferable.
- Where intermediate values should reside.
- Which expressions should remain fused.
- Whether blocking or tiling is beneficial.
- Which backend and kernel configuration should execute the computation.

Do not equate discovering a reusable expression with deciding to materialize it.

The mathematical representation must preserve enough information for different execution backends to make different decisions.

An expression that benefits from preparation on Pallas may be better evaluated inside the ordinary JAX solver. The existing tree benchmarks demonstrate precisely this.

For GPU execution, favor aggressive fusion and persistent kernels. Introduce splitting only when supported by correctness constraints, resource limits or measured performance improvements.

The guiding principle is:

**Fuse aggressively, prepare selectively, split reluctantly.**

## 10. Preserve generality and correctness

The compiler should support arbitrary pure pointwise JAX-compatible mathematics to the extent that it can safely analyze and execute it.

This does not mean every operation must be lowered directly into a Pallas kernel.

A complex computation can potentially be:

- Evaluated by JAX during preparation.
- Executed within the residual persistent kernel.
- Evaluated in blocks.
- Executed through another appropriate backend.
- Left on the general JAX reference path.

Unsupported optimization opportunities must not unnecessarily restrict the mathematical models that users can express.

Preserve differentiation, runtime parameter binding, numerical sampling semantics and the correctness of the original model.

## 11. Validation requirements

Validate the general compiler against diverse mathematical structures rather than exclusively against familiar actuarial functional forms.

Include:

- Additive expressions without exponential links.
- Multiplicative expressions.
- Nonlinear compositions of independently reusable subexpressions.
- Nested functions with mixed dependencies.
- Functions containing all eight dependency classes.
- Shared computations across transitions and payments.
- Interpolated tables and spline functions.
- Independently fitted tree ensembles.
- Neural networks.
- Genuinely inseparable joint functions.
- Cases where preparation is more expensive than recomputation.
- Cases where no useful decomposition exists.

Compare ordinary JAX, manually optimized implementations and automatically optimized implementations.

Measure numerical agreement, gradients, evaluation counts, compilation time, preparation costs, memory consumption and end-to-end execution performance.

The acceptance criterion is not that every model becomes faster. It is that the compiler discovers valid optimization opportunities generically and that the physical optimizer makes sensible decisions about exploiting them.

## 12. Implementation approach

Build upon the existing pointwise compiler, dependency analysis, expression representation, sampling infrastructure and numerical planning.

Do not introduce a parallel optimization architecture for each new workload.

When a new benchmark reveals an optimization opportunity, first determine whether it can be expressed as a general compiler capability.

For every proposed optimization, ask:

1. Can this optimization be described independently of a statistical model family?
2. Can it be expressed in terms of computation graphs, dependencies, algebraic properties or evaluation domains?
3. Would it benefit other mathematical functions exhibiting the same computational structure?
4. Is it mathematically and numerically valid?
5. Does it belong to mathematical analysis or physical execution planning?

Prefer improvements that expand the compiler's general capabilities over improvements that accelerate only one benchmark.

Specialized primitive lowering or optional structured predictor metadata may be appropriate where justified, but neither should be necessary for users to express ordinary mathematical models.

## Definition of success

A user should be able to replace a GLM with a GAM, a GAM with an XGBoost model, an XGBoost model with a neural network, or any of these with a completely different mathematical function without manually redesigning the computational execution.

Jact should discover the exploitable mathematical structure, determine the possible execution strategies and select an appropriate implementation.

**We are building a compiler for actuarial mathematical computations, not a collection of optimized implementations of known actuarial models.**
