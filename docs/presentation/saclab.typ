// Build from the repository root with:
// typst compile --root docs docs/presentation/saclab.typ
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

#let humanoid-learning-curves() = {
  let sac = rgb("#2569AD")
  let full = rgb("#BE531E")
  let paper-sac = (paint: luma(70), thickness: 1.2pt, dash: "dashed")
  let paper-full = (paint: luma(70), thickness: 1.2pt, dash: "dotted")
  let reset-stroke = (paint: luma(115), thickness: 1pt, dash: "dashed")
  let series = (
    (sac, rgb("#2569AD25"), csv("../figures/sac_humanoid_tab3_300k/eval_por_semente.csv")),
    (full, rgb("#BE531E25"), csv("../figures/full_humanoid_tab3_300k/eval_por_semente.csv")),
  ).map(((color, band, rows)) => (color, band, rows.slice(1).map(row => {
    let returns = row.slice(1).map(float)
    let mean = returns.sum() / returns.len()
    let variance = returns.map(value => (value - mean) * (value - mean)).sum() / returns.len()
    (int(row.first()), mean, calc.sqrt(variance))
  })))

  let plot-width = 754pt
  let plot-height = 223pt
  let x(step) = 56pt + step / 300000 * plot-width
  let y(score) = 25pt + (1 - score / 4200) * plot-height
  let point(step, score) = (x(step), y(score))
  let chart-label(body) = text(size: 14pt, fill: luma(65), body)
  let legend(body, stroke) = grid(
    columns: (22pt, auto), column-gutter: 7pt, align: left + horizon,
    line(length: 22pt, stroke: stroke), chart-label(body),
  )

  grid(
    columns: (auto, auto, auto, auto), column-gutter: 24pt,
    legend([Plain SAC], 2.2pt + sac),
    legend([Full method], 2.2pt + full),
    legend([Paper’s SAC at 100k (2,059)], paper-sac),
    legend([Paper’s full method at 100k (605)], paper-full),
  )
  v(13pt)
  block(width: 100%, height: 286pt, spacing: 0pt, {
    for score in (0, 1000, 2000, 3000, 4000) {
      place(top + left, dx: x(0), dy: y(score), line(length: plot-width, stroke: 0.6pt + luma(220)))
      place(top + left, dy: y(score) - 8pt, box(width: 46pt, align(right, chart-label(str(score)))))
    }
    for (_, band, runs) in series {
      let upper = runs.map(((step, mean, sd)) => point(step, mean + sd))
      let lower = runs.rev().map(((step, mean, sd)) => point(step, mean - sd))
      place(top + left, polygon(..upper, ..lower, fill: band, stroke: none))
    }
    for (score, stroke) in ((2059.02, paper-sac), (604.83, paper-full)) {
      place(top + left, dx: x(0), dy: y(score), line(length: plot-width, stroke: stroke))
    }
    for step in (125000, 225000) {
      place(top + left, dx: x(step), dy: y(4200), line(end: (0pt, plot-height), stroke: reset-stroke))
      place(top + left, dx: x(step) + 5pt, dy: 8pt, chart-label[Reset at #(step / 1000)k])
    }
    for (color, _, runs) in series {
      let points = runs.map(((step, mean, _)) => point(step, mean))
      place(top + left, curve(curve.move(points.first()), ..points.slice(1).map(curve.line), stroke: 2.2pt + color))
    }
    for step in (0, 50000, 100000, 150000, 200000, 250000, 300000) {
      let tick = if step == 0 { [0] } else { [#(step / 1000)k] }
      place(top + left, dx: x(step) - 21pt, dy: y(0) + 5pt, box(width: 42pt, align(center, chart-label(tick))))
    }
    place(top + left, dx: x(0), chart-label[Evaluation return])
    place(top + left, dx: x(0), dy: y(0) + 24pt, box(width: plot-width, align(center, chart-label[Environment steps])))
  })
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

    - A stochastic actor and two critics learn from online replay and an entropy weight $alpha$.
    \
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
  [Sestini et al. (2026), Appendix G and Table 4. saclab Pendulum and Hopper results.], [

    - *Pendulum, 20k steps.* Validated plain SAC against two library implementations. Ours scored *−125*, close to Stable-Baselines3 (*−127*) and TorchRL (*−128*).
    - *Hopper, 100k steps.* Used D4RL _medium-v2_ to follow the paper’s reported dataset choice. The full method had a higher mean return than plain SAC in our runs (*1,735~±~762* and *1,168~±~721*) and in the paper (*1,911~±~409* and *1,830~±~480*, as reported). In both cases the full method performed better than SAC in this environment. However, SAC had a lower score in our experiments.
    - *Humanoid, 100k and 300k steps.* Used Minari’s _medium-v0_ (instead of D4RL _medium_) (*7,014.5~±~2,242.6*) because the D4RL catalog does not have a Humanoid dataset.

    #note[Three seeds per Pendulum baseline and five per variant in the main MuJoCo comparisons. MuJoCo final scores average evaluations over the final 10% of the budget. Hopper scores varied widely across seeds.]
  ])

#slide([Experiments], [Humanoid hyperparameters and variants],
  [Sestini et al. (2026), Table 3. saclab Humanoid profile and configuration checks.], [
    We compare both variants on Humanoid-v5 at 100k and 300k steps.

    #data-table((1fr, 1.6fr), ([Shared setting (Paper’s Table 3)], [Value]),
      [Actor and critic networks], [4 hidden layers × 256 units],
      [Discount and optimizer], [0.997, Adam with learning rate 0.0005],
      [Online replay batch], [512 transitions],
      [Warm-up and replay ratio], [25k random steps, then 1 online update per step],
      row-inset: 6pt,
    )

    - *Full method.* Use LayerNorm. Add 512 Minari samples per batch until the first reset. Every 100k online updates, reset and run 6,400 replay updates.
    - *100k SAC checks.* Vary discount, warm-up, replay ratio, network depth, batch size, learning rate, environment version, and LayerNorm.
  ])

#slide([Results], [Humanoid at 100k steps],
  [saclab Humanoid follow-up. Sestini et al. (2026), Table 4.], [
    #data-table((1.6fr, 1.1fr, 1.05fr), ([Variant], [saclab mean ± SD], [Paper, as reported]),
      [Plain SAC], [565 ± 64], [2,059 ± 555],
      [Full method (Minari)], [632 ± 72], [605 ± 48],
    )

    The full method scored close to the paper’s reported return before its first scheduled reset. Plain SAC reached about 27% of the paper’s baseline.

    #note[The full-method score uses evaluations from 90k through 100k in the corrected 300k runs.]
  ])

#slide([Investigation], [Humanoid at 300k steps],
  [saclab Humanoid follow-up and evaluation returns by seed.], [
    #data-table((1.15fr, 1.2fr, 1.1fr, 1.1fr),
      ([Variant], [Final mean ± SD], [120k to 125k], [220k to 225k]),
      [Plain SAC], [2,685 ± 341], [511 to 478], [1,998 to 1,994],
      [Full method], [1,860 ± 232], [756 to 157], [1,336 to 218],
    )

    Plain SAC first exceeded the paper’s 2,059 score at the 235k evaluation. The full method’s mean return fell after both resets.

    #note[The last two columns show mean returns across five seeds before and after each reset. The first reset also removed the Minari dataset. By the second reset, training already used only the agent’s own replay buffer.]
  ])

#slide([Investigation], [Humanoid learning curves and reset points],
  [saclab Humanoid-v5 evaluation returns by seed. Sestini et al. (2026), Table 4.], [
    #humanoid-learning-curves()
    #note[Colored lines show five-seed means. Shading shows ±1 standard deviation.]
  ])

#slide([Conclusion], [What the Humanoid runs reproduced],
  [saclab Humanoid follow-up. Sestini et al. (2026), Appendix G.], [
    - *At 100k steps*, the full method scored close to the paper before any reset. Plain SAC scored much lower than the reported baseline across all tested settings.
    - *At 300k steps*, plain SAC finished ahead of the full method, matching the paper’s ordering at a larger budget. The full method’s return fell sharply after both resets.
    - *Open questions.* The paper’s stronger 100k SAC baseline could not be reproduced and remains unexplained. *The authors’ hypothesis* about the combined effect of resets and high replay *remains unresolved*.
  ])

#slide([References], [Paper, results, and reproduction],
  [Source code and versioned figures are in the saclab repository.], [
    - Sestini et al. (2026). #link("https://rlj.cs.umass.edu/2026/papers/Paper148.html")[_Human-Like Goalkeeping in a Realistic Football Simulation: a Sample-Efficient Reinforcement Learning Approach._] Reinforcement Learning Journal.
    - Haarnoja et al. (2018). #link("https://proceedings.mlr.press/v80/haarnoja18b.html")[_Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor._] ICML.
    - Results in #raw("docs/resultados.md") and #raw("docs/resultados-humanoid.md").
    - Detailed Humanoid investigation in #raw("docs/sac-humanoid.md").

    #note[Reproduction scripts include #raw("scripts/reproduce.sh"), #raw("scripts/tab4_humanoid.sh"), and #raw("scripts/sac_humanoid.sh").]
  ])

#slide([Appendix], [Humanoid SAC settings at 100k],
  [saclab Humanoid follow-up, configuration checks.], [
    #data-table((2.25fr, 0.5fr, 1.35fr), ([SAC configuration], [Seeds], [Final return, mean ± SD]),
      [Table 3 baseline], [5], [565 ± 64],
      [Discount 0.99 (M1)], [2], [573 ± 17],
      [M1 with 10k warm-up steps], [2], [569 ± 39],
      [M1 with replay ratio 2], [2], [569 ± 108],
      [M1 with replay ratio 4], [2], [450 ± 12],
      [Standard SAC settings (M4)], [5], [647 ± 46],
      [M4 with replay ratio 4], [2], [556 ± 17],
      [M4 on Humanoid-v4], [5], [694 ± 57],
      [Table 3 baseline with LayerNorm], [5], [522 ± 52],
      row-inset: 7pt,
    )

    #note[The highest mean was 694 on Humanoid-v4. M4 uses a 2 × 256 network, batch size 256, learning rate 0.0003, discount 0.99, and 10k warm-up steps.]
  ])
