#set math.equation(numbering: "(1)")

= Tuning budget estimation <ch:budget>

This chapter summarises the method that this thesis implements. The method
was proposed by Oľha et al.~@olha2025budget and validated by an experimental
Python implementation that works with simulated tuning on pre-computed tuning
spaces. We first explain why dynamic autotuning needs a budget at all, then
define the quantity the method optimises and the metric used to evaluate it.
After that, we describe how a tuning search converges, which is the property
all three estimators build on, and finally the estimators themselves, their
reported results and their limitations.

== Autotuning and dynamic autotuning

The optimal implementation of a high-performance kernel depends on the
_execution environment_: the hardware it runs on, the properties of its input
and the settings of the application. A kernel that is fastest on one GPU can
be mediocre on another, and the same holds for different input sizes on the
same GPU. An autotuner deals with this by generating many variants of the
kernel, each defined by a combination of values of _tuning parameters_ (for
example the size of a work-group, the amount of data cached in local memory or
the degree of loop unrolling), and by measuring which variant is the fastest.
The set of all variants is called the _tuning space_, one variant is a
_configuration_, and compiling and benchmarking one configuration is a
_tuning step_.

Tuning spaces are typically discrete, non-convex and too large to be searched
exhaustively, so autotuners use stochastic global search. In practice, plain
random search performs comparably to more sophisticated searchers based on
mathematical optimisation, and both share the property that matters for this
thesis: they improve the best configuration quickly at first and find better
configurations less and less often as the search proceeds @olha2025budget.

Autotuning can be performed before deployment, after deployment but before the
application runs (_offline autotuning_), or while the application runs
(_dynamic autotuning_). The Kernel Tuning Toolkit (KTT), for which the library
in this thesis is designed, supports dynamic autotuning: the application keeps
running while KTT tests new configurations, and the output of every tested
configuration is used as part of the application's computation. Dynamic
autotuning is useful whenever the application cannot rely on a configuration
tuned in advance: when it is launched in a new execution environment, for
example on a GPU or with an input it has not been tuned for, tuning starts
together with the application, and when the execution environment changes
during the run, for instance when the size or structure of the input changes,
the kernel can be re-tuned for it.

== Overtuning and undertuning

Dynamic autotuning has a fundamental limitation: it optimises the run time of
the application, but it consumes that same run time. Every tuning step costs
the compilation of a new configuration and the execution of a configuration
that is usually slower than the best one found so far. If the kernel will be
executed only a few times before the execution environment changes, a long
search can never pay off. If it will be executed for weeks, even a small
improvement justifies a long search.

The method therefore distinguishes two failure modes @olha2025budget:

- _overtuning_ --- tuning continues long after a reasonably fast configuration
  has been found, and the overhead of tuning exceeds the time it saves;
- _undertuning_ --- tuning stops too early, and the application runs with a
  configuration that is noticeably slower than what was reachable.

Common stopping rules, such as a fixed number of steps, stopping after a given
number of steps without improvement, or searching the whole space, look only
at the search itself and ignore how long the tuned kernel will run afterwards.
Oľha et al. show how much the right number of steps varies @olha2025budget.
For a GEMM kernel on a GeForce GTX 1070, with a tuning overhead of 100 ms or
1000 ms per step and with $10^4$ or $10^6$ executions of the tuned kernel, the
average optimal number of tuning steps ranges from a single step (matrix
dimensions $128 times 128 times 128$, $10^4$ executions) to 662 steps (dimensions
$2048 times 2048 times 2048$, $10^6$ executions, low overhead). No constant budget, whether chosen
by a rule of thumb or by careful analysis, can be close to optimal across such
conditions.

The key assumption of the method is that the application can estimate in
advance how many times, $\#E$, the tuned kernel will be executed in the
current execution environment, or equivalently how long the kernel will run
before the environment changes. Without this number, there is no way to decide
whether a given amount of tuning is justified. The method considers a single
tuned kernel. The rest of the application, including other independently tuned
kernels, does not affect the decision: it only adds a constant to the total
run time and does not change where the optimum lies @olha2025budget.

== Total application run time <sec:total-time>

=== Cost of a tuning step

A tuning step consists of compiling a configuration (if the tuning parameters
affect compilation), the work of the autotuner and the searcher, and running
the configuration. Oľha et al. distinguish two ways of using the run of a
tested configuration @olha2025budget:

+ the result of the tested configuration is used as part of the application's
  computation, which is only possible in dynamic autotuning and only if the
  properties of the input that influence the kernel run time, such as its
  size, stay the same during tuning#footnote[Otherwise the run times measured
  in different tuning steps would not be comparable, and the autotuner could
  not tell which configuration is actually faster @olha2025budget.]; or
+ the tested configuration is run separately and its result is discarded.

In the first case, only the difference between the run time of the tested
configuration and the best configuration found so far is added to the tuning
overhead, because the kernel execution would have happened anyway. In the
second case, the whole run is added to the overhead. Dynamic autotuning in KTT
follows the first option, which is also the default assumption of the method.
In both cases the cumulative cost of tuning grows monotonically with the
number of steps.

=== Total run time and the ideal stopping point

The quantity the method minimises is the _total application run time_: the
time spent on tuning plus the time spent executing the kernel afterwards. If
tuning stops after $x$ steps, the application runs
$ T(x) = "cost"(x) + (\#E - x) dot "best"(x), $ <eq:total-time>
where $"cost"(x)$ is the cumulative cost of the first $x$ tuning steps and
$"best"(x)$ is the run time of the fastest configuration found in those $x$
steps @olha2025budget. The remaining $\#E - x$ executions all use this best
configuration.

The two terms pull in opposite directions. $"cost"(x)$ grows with every step,
while $"best"(x)$ only decreases, and does so in discrete jumps whenever a
faster configuration is found. The balance depends on $\#E$: the more
executions follow the tuning, the more a small improvement of $"best"(x)$ is
worth, and the later the optimal stopping point lies.

For a single tuning run, $T(x)$ is not smooth. Between two improvements it only
grows, because each step adds cost and saves nothing, and it drops whenever a
faster configuration is found. It therefore has many local minima, one just
after each improvement. The global minimum is the _ideal stopping point_ of
that run. @fig:stopping-points shows that the distance from the ideal step says
little about the result: a stop just before an improvement can be close to the
ideal step and still far from the ideal total run time, while a stop well
after the ideal step can come close to it if it finds a faster configuration
on the way.

#figure(
  image("./figures/olha-fig6-stopping-points.jpg", width: 75%),
  caption: [
    Total application run time of a single tuning run for every possible
    stopping point. (A) a stop close to the optimal number of steps, but with
    considerably worse total run time; (B) the optimal stopping point; (C) a
    stop that significantly overshoots the optimal number of steps, but ends
    near the optimal total run time because it finds a faster configuration;
    (D) the optimal configuration of the kernel, which does not give the
    optimal total run time because it takes too long to find. Reprinted from
    @olha2025budget.
  ],
) <fig:stopping-points>

=== Evaluation against the idealised benchmark

The ideal stopping point can only be determined in hindsight, once the whole
run is known. This gives a simple and informative metric for any stopping
rule: the total run time at the step where the rule stopped, compared with the
total run time at the ideal stopping point of the same run, expressed as a
percentage. Oľha et al. call the ideal stopping point the _idealised benchmark_
and the difference _underperformance_ @olha2025budget. A value of 16 means
that the application ran 16 % longer than it would have with the best possible
stopping decision for that run.

Because the ideal stopping point is different in every run, the comparison has
to be made run by run and only then averaged. An averaged $T(x)$ curve
(@fig:total-time a) shows the general trade-off of a tuning scenario well, but
it hides the discontinuities of the individual runs (@fig:total-time b) and is
misleading as a basis for evaluation: its minimum is an average ideal step,
and even a budget equal to this average loses performance in individual runs.
Oľha et al. illustrate this with constant budgets: for a small GEMM kernel
with a short run and low overhead, the best constant budget is a single step,
and the application still underperforms by 19 % on average, because one step
is too few in some runs @olha2025budget. This observation is the main argument
for estimating the budget dynamically, from the run that is actually in
progress.

#figure(
  image("./figures/olha-fig5-total-time.jpg", width: 100%),
  caption: [
    Total application run time if tuning is stopped after a given number of
    steps and the application continues with the best configuration found so
    far: (a) averaged over 1000 simulated tuning runs in the same execution
    environment, (b) a single tuning run. Reprinted from @olha2025budget.
  ],
) <fig:total-time>

== Convergence of tuning search <sec:convergence>

To decide when to stop tuning, an estimator has to predict whether further
steps will still pay off, and therefore how quickly the tuned kernel will keep
getting faster. All estimators of the method obtain this prediction from the
rate at which the search converges towards the optimum. This section describes
that rate, first for random search and then in a more general form.

A single random search behaves randomly: it can find the optimal configuration
in the first few steps, in which case the rest of its convergence curve is
flat, or it can start with very slow configurations and converge steeply.
Averaging many simulated searches in the same tuning space removes this
randomness and gives a _convergence function_ that describes how efficient the
searcher is in that space. For pure random search in a space where fast and
slow configurations are distributed uniformly, the function has a reciprocal
form @olha2025budget:
$ t(x) = (overline(t) - t^*) / x + t^*, $ <eq:convergence>
where $t(x)$ is the expected run time of the fastest configuration found after
$x$ steps, $overline(t)$ is the run time of an average configuration and $t^*$
is the run time of the optimal configuration. The term $(overline(t) - t^*) / x$
is the expected remaining gap to the optimum, which shrinks roughly as $1/x$.

Real tuning spaces are rarely uniform, and a searcher other than random search
changes the shape of the curve. The method therefore fits the more flexible
function
$ "pred"(x) = b / x^a + c, $ <eq:fit>
which contains @eq:convergence as the special case $a = 1$,
$b = overline(t) - t^*$ and $c = t^*$. The parameter $c$ is the level the
curve approaches, i.e. the predicted best achievable run time, $b$ sets the
size of the remaining gap and $a$ how quickly it closes. Oľha et al. report
that the simpler form $b / x + c$ also works relatively well, but use
@eq:fit for its flexibility @olha2025budget.

// TODO obrázok: best-so-far jedného behu a priemer cez behy s fitom b/x^a + c

The shape of the curve also explains the class of searchers the method
supports. It assumes a searcher that gradually improves the best configuration
without pauses in convergence, which holds for random search and for global
searchers based on mathematical optimisation. Searchers that first collect a
sample, build a surrogate model and then converge faster, or searchers that
repeatedly restart a local search, do not follow such a curve and are outside
the scope of the method @olha2025budget.

== Budget estimators

Combining the predicted convergence with the cost of tuning gives an estimate
of the total run time for any stopping point that has not been reached yet:
$ T(x) = x dot C_i + (\#E - x) dot "pred"(x), $ <eq:predicted-total>
where $C_i$ is the average cost of one tuning iteration and $"pred"(x)$ is the
fitted curve from @eq:fit @olha2025budget. This is the same principle as
@eq:total-time, with the measured values replaced by predictions. The step
that minimises @eq:predicted-total is the estimated optimal stopping point, and
the number of steps remaining until it is the current _tuning budget_.

The three estimators described in this section differ in what information
they use: only data from the current run, mostly historical data, or both,
weighted according to the phase of the tuning.

=== Regression on the current run <sec:regression>

The first estimator uses no prior knowledge of the tuning space, only data
gathered during the current tuning run. It records the best run time found
after each step, fits @eq:fit to these points, minimises
@eq:predicted-total and sets the budget accordingly. Oľha et al. repeat the fit
after every tuning step @olha2025budget.

Fitting a few noisy points is the weak spot of this estimator, especially at
the beginning of the search. Oľha et al. discuss two extreme cases
@olha2025budget:

+ _The optimum is found right at the beginning._ The best-so-far values stay
  constant, the curve is fitted as a constant function, the estimator predicts
  no further improvement and stops as soon as it is allowed to decide. Since
  there is no way to recognise the optimum as such, the steps made until then
  are necessarily overtuning.
+ _The search starts with a few very slow configurations._ The first points
  make the curve atypically steep, the estimator overestimates the improvement
  still to come, and it keeps tuning for too long.

To limit the second case, the fit does not have to start at the first data
point. It can skip a number of initial steps, and it requires a minimum number
of points before the first decision; Oľha et al. use at least six points
@olha2025budget. Together, these two parameters define a _lower bound_ on the
number of tuning steps: the number of steps the estimator always performs
before it is allowed to make its first decision. The estimator also restricts
how the budget may change: a newly computed budget may only _increase_ the
current budget after a faster configuration has been found, otherwise the
budget can only shrink. Without this rule, a steep curve caused by a few slow
early configurations could keep extending the budget even though the search
has stagnated.

A situation similar to the first case has a consequence that is important for
the rest of this thesis. The search can find a good, but not optimal,
configuration early, and then go for several steps without improvement simply
because better configurations are rare and the searcher needs time to find
one. If this happens within the first fitted points, the curve looks flat just
as in the first case, the fit predicts no improvement, the budget drops to
zero and tuning stops at the lower bound. Unlike in the first case, stopping
is a mistake here: the current configuration is not the optimum, and searching
longer would pay off. Oľha et al. name this explicitly as the main problem of
a purely regression-based estimator: with a lower bound that is too low, the
method "might stop at the first possible moment simply due to not having
enough representative samples of the tuning space and underestimating future
improvement" @olha2025budget. A lower bound that is too high has the opposite
effect and forces overtuning in scenarios where the optimal number of steps is
small.

=== Regression with historical data <sec:history>

The second estimator uses data from a previous tuning of the same kernel. It
builds on earlier work of the same authors @olha2020historical, which showed
that even though the optimal configuration differs between GPUs, the
proportion of fast and slow configurations in a tuning space and the
importance of individual tuning parameters stay similar across processors of
the same class. When the search is random, the number of steps needed to reach
a well-performing configuration should therefore also be similar.

The most straightforward use of historical data is to simulate many searches
in the historical tuning space, compute the ideal stopping point of each by
@eq:total-time and use their average directly as the budget. Oľha et al. call
this value the historically optimal number of tuning steps, $O_"hist"$. Because
the optimal budget depends on the tuning overhead and on $\#E$, $O_"hist"$ can
only be computed once these are known, typically after the application has
started @olha2025budget. Used directly as the budget, $O_"hist"$ does not
react to the current run at all, since nothing is fitted to it. It is
therefore only meaningful when the current tuning closely resembles the
historical one; with a different input or on a different GPU, the ratio of
kernel run time to tuning overhead changes and so does the optimal number of
steps. In this method, $O_"hist"$ serves mainly as one of the two components
of the hybrid estimator described in @sec:hybrid.

The estimator evaluated by Oľha et al. uses the historical data differently.
Before tuning, it simulates many searches in the historical tuning space,
averages their best-so-far curves into a convergence function and fits it with
@eq:fit. The parameters $a$ and $b$, which describe the _shape_ of the curve,
are stored. During tuning, the estimator works like the regression estimator,
but fits only the constant $c$ to the current run and keeps $a$ and $b$ from
history @olha2025budget. The curve can then only shift up or down to match the
absolute speed of the current kernel. This makes the estimator less responsive
to the current run, but also much less sensitive to the extremes described in
@sec:regression: a good configuration found early does not make the curve
flat, and a few slow configurations at the start do not make it atypically
steep.

=== Hybrid estimator <sec:hybrid>

The third estimator addresses the weaknesses of both previous approaches. The
regression works well once enough data has been collected, but at the
beginning of the search it knows little about the tuning space and easily
stops too early. Historical data gives a reasonable estimate from the very
first step, but cannot adapt to the current run. The hybrid estimator
therefore uses both, weighted according to the phase of the tuning: it relies
on the historical estimate at first and gradually hands control over to the
regression.

The budget is a weighted average of the regression budget from
@sec:regression and a budget derived from the historically optimal number of
steps $O_"hist"$. The weights shift from the historical part to the regression
as the search approaches $O_"hist"$ @olha2025budget:
$ W_"reg" (x) = min(1, x / O_"hist"), quad W_"hist" (x) = 1 - W_"reg" (x). $ <eq:weights>
In the reference Python implementation, the historical part is the number of
steps remaining until $O_"hist"$, so the budget after $x$ steps is
$ B(x) = W_"reg" (x) dot B_"reg" (x) + W_"hist" (x) dot (O_"hist" - x), $
where $B_"reg" (x)$ is the budget estimated by regression. At the beginning of
the search the historical part dominates, so even when the regression predicts
no improvement, the budget stays positive as long as the historical data
suggests that more steps are typical. As the search approaches $O_"hist"$, the
weight shifts to the regression, which takes over completely once $O_"hist"$
steps have been made.

The historical part only discourages undertuning; it never shortens tuning
that the regression wants to continue. Its drawback is that $O_"hist"$ depends
on the ratio of kernel run time to tuning overhead in the historical data. If
the current input is much smaller or much larger, or if the tuning overhead
differs, this ratio changes and $O_"hist"$ no longer matches the current
scenario. Oľha et al. suggest rescaling $O_"hist"$ according to the current
ratio as a possible improvement @olha2025budget.

== Reported results and limitations <sec:paper-results>

Oľha et al. evaluated the three estimators on a benchmark set of kernels
commonly used in high-performance computing, exhaustively tuned on four NVIDIA
GPUs and one AMD GPU, using simulated tuning: instead of compiling and running
a configuration, the simulation read its measured run time from the
pre-computed tuning space @olha2025budget. Each scenario combined a low
(100 ms) or high (1000 ms) tuning overhead with a short ($10^4$ executions) or
long ($10^6$ executions) application run and was repeated 1000 times, each
time with its own idealised benchmark. Data from the GTX 1070 served as the
historical data for all GPUs.

In most scenarios, the total run time stayed close to the idealised benchmark:
the vast majority of scenarios added less than 50 % to the optimal total run
time, and the worst case added 132 % @olha2025budget. The worst results
appeared for fast kernels in short runs with high overhead, where a single
unnecessary tuning step costs a large share of the total run time and some
overtuning is unavoidable even when the estimator stops at the first possible
moment. Comparing the estimators, the hybrid estimator tended to significantly
outperform the other two in long runs, because it prevents severe undertuning
caused by an unlucky stop at the first possible point. Interestingly, the
estimator using historical data did not perform notably better on the
GTX 1070 itself, even though its parameters came from that very GPU: the
result is still dominated by the randomness of the individual run, especially
by the first few configurations it finds @olha2025budget.

Oľha et al. also list the main limitations and open questions of the method
@olha2025budget:

- it assumes a searcher with a smooth convergence, so searchers that combine
  global and local search or build a surrogate model are not covered;
- the historical part of the hybrid estimator assumes a constant ratio of
  kernel run time and tuning overhead, and degrades when the input size
  differs strongly from the historical data;
- all experiments were performed in simulation on pre-computed tuning spaces,
  which "leaves open the question of how the methods should be incorporated
  into an autotuner on a technical level".

The last point is the starting point of this thesis. The method exists as an
experimental Python implementation that reads pre-computed tuning spaces; to
be used in practice, it has to run inside an autotuner, follow a real tuning
process step by step, and cost much less than the tuning it controls. The
following chapters describe a library that fulfils these requirements for KTT
and evaluate it in dynamic autotuning on a real GPU.