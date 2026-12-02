// Build from the repository root with:
// typst compile --root docs docs/presentation.typ
#set document(
  title: "How do hard resets and replay bursts affect learning?",
  description: "A cross-benchmark study of hard resets and post-reset replay in Soft Actor-Critic.",
)
#set text(font: ("Open Sans", "New Computer Modern"), size: 21pt, lang: "en")
#set par(leading: 0.65em)
#set list(spacing: 0.8em, indent: 4pt, body-indent: 10pt)
#set page(width: 960pt, height: 540pt, margin: (x: 64pt, top: 50pt, bottom: 57pt))

#let note(body) = text(size: 15pt, fill: luma(75), body)

#let slide(section, heading, source, body) = page(
  footer: grid(
    columns: (1fr, auto),
    note(source),
    context note(str(counter(page).get().first())),
  ),
  {
    text(size: 16pt, fill: luma(75), section)
    v(8pt)
    block(spacing: 0pt, text(size: 37pt, weight: "bold", heading))
    v(26pt)
    body
  },
)

#let data-table(columns, headings, numeric: (), ..cells) = table(
  columns: columns,
  align: (column, _) => if column in numeric { right + horizon } else { left + horizon },
  inset: (x: 9pt, y: 8pt),
  stroke: (_, row) => (bottom: if row == 0 { 0.9pt + luma(105) } else { 0.5pt + luma(200) }),
  table.header(..headings.map(heading => text(size: 17pt, weight: "bold", heading))),
  ..cells.pos(),
)

#page(fill: rgb("#11243D"))[
  #set text(fill: white)
  #set par(leading: 0.5em)
  #v(1fr)
  #block(spacing: 0pt, text(size: 46pt, weight: "bold")[
    How do hard resets and \ high replay ratio affect learning?
  ])
  #v(27pt)
  #line(length: 58pt, stroke: 2pt + rgb("#A8C8EB"))
  #v(16pt)
  #block(spacing: 0pt)[
    An investigation of Soft Actor-Critic and the modifications proposed in \
    _Human-Like Goalkeeping in a Realistic Football Simulation: \
    a Sample-Efficient Reinforcement Learning Approach_
  ]
  #v(12pt)
  #text(size: 18pt, weight: "semibold", fill: rgb("#A8C8EB"))[Alessandro Sestini et al. (2026)]
  #v(1fr)
]

#slide([Motivation], [The hypothesis beyond Humanoid],
  [Sestini et al. (2026), Appendix G and Table 4. saclab Humanoid results.], [
    Sestini et al. hypothesize that combining hard resets with high replay ratios may impair representation learning in high-dimensional tasks that require coordination over many steps.

    - *Humanoid reproduction.* The full method scored close to the paper before its first reset. Our plain SAC baseline scored much lower than the paper’s. And we could only reach the paper’s score by increasing the training horizon.

    *Research question.* After a hard reset, does the paper’s high replay ratio help or hurt recovery? How does its effect vary across tasks?
  ])

#slide([Motivation], [Humanoid reset ablation at 300k steps],
  [Humanoid-v5, Table 3 profile. saclab ablation and reproduction evaluations.], [
    #grid(
      columns: (566pt, 1fr),
      column-gutter: 22pt,
      align: top + left,
      image("figures/sac_humanoid/curves_300k_sac_full_ablation_2seeds.png",
        width: 100%,
        alt: "Humanoid-v5 evaluation returns through 300k environment steps for SAC, SAC+full, and ablations without resets or without recovery updates. Returns drop sharply at the marked resets."),
      [
        *Both reset variants lose return at the marked resets.*

        #note[Purple shows the reset-free variant that also does not perform replay burst. Green shows resets with zero recovery updates.]

        #note[Lines show two-seed means. Bands show ±1 SD.]
      ],
    )
  ])

#slide([Background], [SAC and the two experimental factors],
  [Haarnoja et al. (2018). Sestini et al. (2026), §3.3 and Appendix G.], [
    - *Plain SAC.* A stochastic actor and two critics learn from online replay.
    - *SAC+full.* Adds LayerNorm and mixes external offline data with online replay.
    - *Hard reset.* Reinitialize the actor and critics at a scheduled point in training.
    - *Online replay ratio.* Gradient updates per environment step after warm-up.
    - *High replay after a reset.* The paper pauses environment interaction for a burst of training from the replay buffer, then resumes online training.
  ])

#slide([Benchmarks], [Three tasks beyond Appendix G],
  [Gymnasium and Gymnasium-Robotics documentation. AntMaze experiment branch.], [
    #data-table((1.05fr, 1.9fr), ([Benchmark], [Control task]),
      [MuJoCo HumanoidStandup], [Rise from the ground and maintain balance.],
      [Robotics Pick-and-Place], [Grasp an object and move it to a target.],
      [Robotics AntMaze], [Navigate a quadruped from a fixed start to a fixed goal.],
    )

    *AntMaze reward.* Training subtracts 1 from the reward in the critic target, giving a −1 penalty before reaching the goal. Evaluation uses the original environment reward.

    #note[Use the observation and action dimensions of each run’s wrapper, the episode limit, and time to goal where applicable to describe task demands.]
  ])

#slide([Experiment design], [Variants in the Humanoid ablation],
  [Humanoid-v5 ablation and reproduction run configurations.], [
    All four variants in the graph use the Table 3 profile and online replay ratio 1.

    #data-table((1.55fr, 0.7fr, 1fr, 1.15fr),
      ([Variant], [Hard resets], [Post-reset updates], [External offline data]),
      [Plain SAC (vi)], [Off], [0], [Off],
      [SAC+full (i)], [On], [6,400], [Until first reset],
      [SAC+full, reset-free (ii)], [Off], [0], [Throughout training],
      [SAC+full, zero recovery (v)], [On], [0], [Until first reset],
      numeric: (2,),
    )

    #note[Resets occur at determined environment steps. External data supplies half of each batch while active.]
  ])

#slide([Experiment design], [Controls for follow-up runs],
  [saclab reset and offline replay implementation.], [
    - *Match reset timing.* Compare recovery settings at the same reset points in environment steps. Check the realized reset points in the event logs.
    - *Match offline-data exposure.* Use the same external dataset and sampling schedule within each comparison.

    *To isolate the hard reset*, compare reset and reset-free runs with zero recovery updates and the same environment-step budget.
  ])

#slide([Analysis plan], [How to compare learning stability],
  [Planned outputs for the cross-benchmark runs.], [
    - *Final performance.* Report mean evaluation return and variability across seeds within each task. Include goal success for Pick-and-Place and AntMaze.
    - *Learning curves.* Use environment steps on the horizontal axis. Mark the realized reset times and show variability across seeds.
    - *Reset and recovery.* Compare the last evaluation before a reset with the first after it. Report how many environment steps it takes to regain the pre-reset score.

    #note[The cross-benchmark experiments are in progress.]
  ])

#slide([Analysis plan], [What the replay burst comparison tests],
  [Within-task comparison of matched SAC+full conditions.], [
    Compare SAC+full with the zero-recovery variant. Both reset at the same points and use one online update per environment step.

    - *Effect of the burst.* Check whether the replay burst leads to larger drops, slower recovery, or lower final scores.
    - *Across tasks.* Report where the burst helps or hurts recovery and describe the tasks’ coordination demands.

    #note[This comparison estimates the burst’s effect after a reset. A test of the interaction would also need a burst scheduled without a reset.]
  ])

#slide([References], [Papers and benchmark protocols],
  [The complete Humanoid reproduction is preserved in a companion deck.], [
    - Sestini et al. (2026). #link("https://rlj.cs.umass.edu/2026/papers/Paper148.html")[_Human-Like Goalkeeping in a Realistic Football Simulation: a Sample-Efficient Reinforcement Learning Approach._ Appendix G and Table 4.]
    - Haarnoja et al. (2018). #link("https://proceedings.mlr.press/v80/haarnoja18b.html")[_Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor._]
    - Benchmark documentation. #link("https://gymnasium.farama.org/environments/mujoco/humanoid_standup/")[HumanoidStandup], #link("https://robotics.farama.org/envs/fetch/pick_and_place/")[Pick-and-Place], and #link("https://robotics.farama.org/envs/maze/ant_maze/")[AntMaze].
    - Repository sources. #raw("docs/resultados-humanoid.md"), #raw("humanoid-reproduction.typ"), and #link("https://github.com/luizth/inf-rl-sac/tree/exp/antmaze-hipotese-humanoid")[the AntMaze experiment branch].
  ])

#slide([Appendix], [Humanoid reproduction],
  [Sestini et al. (2026), Table 4. saclab Humanoid follow-up.], [
    #data-table((1.6fr, 1fr, 1fr), ([Budget and source], [Plain SAC], [SAC+full]), numeric: (1, 2),
      [100k, paper], [2,059 ± 555], [605 ± 48],
      [100k, reproduction], [565 ± 64], [632 ± 72],
      [300k, reproduction], [2,685 ± 341], [1,860 ± 232],
    )

    The full method’s first reset fell at 125k environment steps. In the 300k runs its return dropped after resets at 125k and 225k.

    #note[The reproduction reports mean ± SD across five seeds. Paper values are shown as reported. The companion deck contains the learning curves and configuration checks.]
  ])
