// Build from the repository root with:
// typst compile docs/presentation/saclab.typ
#set document(
  title: "Why did the method struggle on Humanoid?",
  description: "An investigation of the Humanoid benchmark result reported by Alessandro Sestini et al.",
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

#let data-table(columns, headings, row-inset: 9pt, ..values) = {
  table(
    columns: columns,
    align: (x, _) => if x == 0 { left + horizon } else { right + horizon },
    inset: (x: 9pt, y: row-inset),
    stroke: (x, y) => (bottom: if y == 0 { 0.9pt + luma(105) } else { 0.5pt + luma(200) }),
    table.header(..headings.map(heading => text(size: 17pt, weight: "bold", heading))),
    ..values.pos(),
  )
}

#page(fill: rgb("#11243D"))[
  #set text(fill: white)
  #set par(leading: 0.5em)
  #v(1fr)
  #block(spacing: 0pt, text(size: 53pt, weight: "bold")[
    Why did the method \ struggle on Humanoid?
  ])
  #v(27pt)
  #line(length: 58pt, stroke: 2pt + rgb("#A8C8EB"))
  #v(16pt)
  #block(spacing: 0pt)[
    A further investigation of the method proposed in \ "Human-Like Goalkeeping in a Realistic Football Simulation: \
    a Sample-Efficient Reinforcement Learning Approach"
  ]
  #v(12pt)
  #text(size: 18pt, weight: "semibold", fill: rgb("#A8C8EB"))[Alessandro Sestini et al. (2026)]
  #v(1fr)
]

#slide([Introduction], [Does the paper’s explanation hold?],
  [Sestini et al. (2026), Appendix G and Table 4. saclab Humanoid follow-up.], [
    Sestini et al. developed a method to train a football goalkeeper’s positioning policy and evaluated it on four MuJoCo benchmarks.

    - On Humanoid at 100k environment steps, plain SAC scored *2,059* and the proposed method scored badly at only *605*. *The authors hypothesize* that hard resets and high replay ratios destabilize learning on Humanoid.

    #align(center, block(width: 60%)[
      #data-table((1.6fr, 1fr), ([Humanoid at 100k steps], [Paper’s mean return]),
        [Plain SAC], [2,059],
        [Proposed method], [605],
        row-inset: 6pt,
      )
    ])

    - *We investigate* the 100k comparison and extend training to 300k steps. At 100k steps, plain SAC and the full method achieved similar returns in our runs, leaving the gap reported in the paper *unexplained*.
  ])

#slide([Background], [Soft Actor-Critic and the proposed method],
  [Haarnoja et al. (2018). Sestini et al. (2026), §3.3, Table 3 and Appendix G.], [
    #set list(spacing: 0.35em)
    SAC trains a stochastic policy to maximize reward while keeping its actions diverse.

    $ J(pi) = EE_(tau tilde pi) [ sum_(t=0)^infinity gamma^t (r_t + alpha cal(H)(pi(. | s_t))) ] $

    - *Plain SAC.* A stochastic actor and twin critics learn from online replay. The agent optimizes the entropy weight $alpha$ toward a target.
    - *Algorithm modifications in MuJoCo:*
      - Use expert offline data to accelerate the training.
      - Sample 50/50 from the external dataset and online replay.
      - Apply LayerNorm to the actor and critics.
      - Reinitialize the actor and critics every 100,000 online gradient updates.
      - Drop the external dataset at the first reset.
      - Take 6,400 gradient updates on stored experience after each reset.
  ])

#slide([Methodology], [Reproduction protocol],
  [Sestini et al. (2026), Table 3 and Appendix G. saclab Table 3 profile.], [
    - *Implementation.* Compare plain SAC and the full method using the same configuration profile based on Table 3 from the paper. MuJoCo uses a fixed task (e.g. Humanoid locomotion).
    - *Warm-up and updates.* Take 25k random actions, then make one online gradient update per environment step.
    - *Full-method resets.* Reset every 100k gradient updates, then take 6,400 replay updates. Drop the external dataset at the first reset.
  ])

#slide([Methodology], [When does the first reset happen?],
  [Sestini et al. (2026), Table 3 and Appendix G. saclab Table 3 profile.], [
    The reset schedule counts online gradient updates. During the random-action warm-up, the agent only collects transitions.

    #data-table((1.45fr, 0.9fr, 1.1fr), ([Milestone], [Environment steps], [Online gradient updates]),
      [Random warm-up ends], [25,000], [0],
      [Paper’s benchmark budget ends], [100,000], [75,000],
      [First full-method reset], [125,000], [100,000],
    )

    Following the paper’s reported procedure, *the 100k comparison measures the full method before its first reset.*
  ])

#slide([Experiments], [Benchmarks and offline datasets],
  [Sestini et al. (2026), Appendix G. saclab environment registry and results.], [
    Appendix G reports using D4RL _medium_ data for MuJoCo.

    - *Pendulum, 20k steps.* Validate plain SAC against two library implementations.
    - *Hopper, 100k steps.* Use D4RL _medium-v2_ to follow the paper’s reported dataset choice.
    - *Humanoid, 100k and 300k steps.* Use Minari’s #raw("mujoco/humanoid/medium-v0") because the D4RL catalog lacks a Humanoid dataset.

    #note[Three seeds per Pendulum baseline and five per variant in the main MuJoCo comparisons. MuJoCo final scores average evaluations over the final 10% of the budget.]
  ])

#slide([Results / E0], [SAC validation on Pendulum],
  [saclab results, E0. Pendulum-v1, 20k environment steps, three seeds.], [
    #data-table((1.65fr, 0.8fr, 1.1fr), ([Implementation], [Final IQM return], [95% bootstrap CI]),
      [saclab], [−125.0], [[−137.5, −116.1]],
      [Stable-Baselines3], [−126.6], [[−138.1, −116.9]],
      [TorchRL], [−127.6], [[−136.4, −119.8]],
    )

    All three implementations reach similar returns on Pendulum. Their learning curves overlap after about 9k environment steps.

    #note[IQM is the interquartile mean. Stable-Baselines3 checks the full training loop. TorchRL checks the loss and target updates within the saclab loop.]
  ])

#slide([Results], [Hopper at 100k steps],
  [saclab Hopper results. Sestini et al. (2026), Table 4.], [
    #data-table((1.6fr, 1.1fr, 1.05fr), ([Variant], [saclab mean ± SD], [Paper, as reported]),
      [Plain SAC], [1,168 ± 721], [1,830 ± 480],
      [Full method (D4RL)], [1,735 ± 762], [1,911 ± 409],
    )

    Both studies report a higher mean return for the full method. The five-seed reproduction shows wide variation across runs.
  ])

#slide([Results], [Humanoid at 100k steps],
  [saclab Humanoid follow-up. Sestini et al. (2026), Table 4.], [
    #data-table((1.6fr, 1.1fr, 1.05fr), ([Variant], [saclab mean ± SD], [Paper, as reported]),
      [Plain SAC], [565 ± 64], [2,059 ± 555],
      [Full method (Minari)], [632 ± 72], [605 ± 48],
    )

    The full method’s score is close to the paper’s. The main discrepancy is plain SAC, which reaches about 27% of the reported score.

    #note[The full-method score uses evaluations from 90k through 100k in the corrected 300k runs.]
  ])

#slide([Investigation], [Humanoid SAC settings at 100k],
  [saclab Humanoid follow-up, configuration checks.], [
    #data-table((2.25fr, 0.5fr, 1.35fr), ([SAC configuration], [Seeds], [Final return, mean ± SD]),
      [Table 3 baseline], [5], [565 ± 64],
      [Discount 0.99 (M1)], [2], [573 ± 35],
      [M1 with 10k warm-up steps], [2], [569 ± 11],
      [M1 with replay ratio 2 or 4], [2 each], [569 ± 108 / 450 ± 12],
      [Standard SAC settings (M4)], [5], [647 ± 46],
      [M4 with replay ratio 4], [2], [556 ± 17],
      [M4 on Humanoid-v4], [5], [694 ± 57],
      [Table 3 baseline with LayerNorm], [5], [522 ± 52],
      row-inset: 7pt,
    )

    #note[The highest mean was 694 on Humanoid-v4. M4 uses a 2 × 256 network, batch size 256, learning rate 0.0003, discount 0.99, and 10k warm-up steps.]
  ])

#slide([Investigation], [Humanoid at 300k steps],
  [saclab Humanoid follow-up and evaluation returns by seed.], [
    #data-table((1.15fr, 1.2fr, 1.1fr, 1.1fr),
      ([Variant], [Final mean ± SD], [120k to 125k], [220k to 225k]),
      [Plain SAC], [2,685 ± 341], [511 to 478], [1,998 to 1,994],
      [Full method], [1,860 ± 232], [756 to 157], [1,336 to 218],
    )

    Plain SAC passed the paper’s 2,059 score at the 235k evaluation. The full method’s mean return fell at both reset points.

    #note[The last two columns compare mean evaluation returns across five seeds immediately before and after the full method’s scheduled resets.]
  ])

#slide([Conclusion], [What the Humanoid runs reproduced],
  [saclab Humanoid follow-up. Sestini et al. (2026), Appendix G.], [
    - *At 100k steps*, the full method scored close to the paper. Plain SAC scored much lower, including across the configuration checks.
    - *At 300k steps*, plain SAC moved ahead of the full method, matching the paper’s ordering at a larger budget.
    - *Open question.* The cause of the paper’s stronger 100k SAC baseline remains unclear. The 300k comparison varies several components together, so the size of the reset effect also remains open.
  ])

#slide([References], [Paper, results, and reproduction],
  [Source code and versioned figures are in the saclab repository.], [
    - Sestini et al. (2026). #link("https://rlj.cs.umass.edu/2026/papers/Paper148.html")[_Human-Like Goalkeeping in a Realistic Football Simulation: a Sample-Efficient Reinforcement Learning Approach._] Reinforcement Learning Journal.
    - Haarnoja et al. (2018). #link("https://proceedings.mlr.press/v80/haarnoja18b.html")[_Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor._] ICML.
    - Results in #raw("docs/resultados.md") and #raw("docs/resultados-humanoid.md").

    #note[Reproduction scripts include #raw("scripts/reproduce.sh"), #raw("scripts/tab4_humanoid.sh"), and #raw("scripts/sac_humanoid.sh").]
  ])
