# Speed-up bar chart

A strip for the poster: two bars in linear scale, the running time of dbarts
and the one of bartz on GPU, which the article says is 500 times shorter.

```sh
uv run python poster/barplot/speedup.py    # the computation, spelled out
uv run python poster/barplot/plot.py       # the figure, to plots/barplot.pdf
uv run python poster/barplot/sampler.py    # the figure in every style, to plots/sampler.pdf
uv run pytest poster/barplot/test_speedup.py
```

## The factor

The article reads the factor off the lines of its main timing figure
(`article/time-single.pdf`: time per MCMC iteration against n, at p = 100 with
200 trees) in two steps, because dbarts was not timed at the sizes where the
GPU gains the most. `speedup.py` takes the same two steps on the results behind
those lines, each as the ratio of the times at the largest n at which both
were measured:

| Step | Files in `results/` | At n | Ratio |
| --- | --- | --- | --- |
| bartz over dbarts, both on the Apple M1 Pro | `benchmark-dbarts-Apple_M1_Pro.json`, `benchmark-bartz-Apple_M1_Pro.json` | 2^20 | 5.58 |
| bartz on the RTX PRO 5000 over bartz on the M1 Pro | `benchmark-bartz-Apple_M1_Pro.json`, `benchmark-bartz-NVIDIA_RTX_PRO_5000_Blackwell.json` | 2^23 | 95.4 |
| Product | | | 532 |

The article states them as 5x, 100x and 500x.

The bars are the times at n = 2^23 = 8 388 608, for 1000 MCMC iterations: the
one of bartz on GPU is measured (19.6 s), the one of dbarts is 5.58 times the
time of bartz on the same CPU (2.9 h), i.e., it is extrapolated from n = 2^20
by assuming that the ratio between the two stays the same. From 2^17 to 2^20
that ratio grows from 4.0 to 5.6.

## The figure

`plot.py` draws a plain horizontal bar chart at its printed size, 135.2 × 7 cm
by default, where the bar of dbarts is 128 cm long and the one of bartz 2.4 mm.
`--width` and `--height` are in centimeters on the poster. `--fontsize`, in
points on the poster, enlarges with the text everything else the default style
of matplotlib measures in points, the lines and the ticks, so that the figure
looks like the usual plot at that size. The bars start at the inner edge of the
axis line instead of its center, which would hide a fifth of the short one.
The page has no background around the axes, which are white: on the poster,
the ticks and their labels are on whatever is under the figure.
The figure goes to `plots/`, which is not in git.

To leave the width to the bars and make the strip lower, what would be around
the axes is inside them. The bars are named in their labels instead of on the
vertical axis, which keeps only a tick for each bar: the label of bartz is
beside its bar, the one of dbarts in its bar, near the start. The label of the time axis is not below it but in the
corner that the bars leave free, like a legend.

Both bars are red, the color of BART in the timeline figure. The one of dbarts
is an outline, because a solid one would be 130 cm of red. What fills it is up
to three options:

- `--hatch`: a pattern of matplotlib, out of `/ \ | - + x . o O *`, or empty
  for none; `x` by default. Repeating the symbol makes the pattern denser, and
  symbols combine.
- `--hatch-width`: the width of the lines of the pattern, in points on the
  poster, 2 by default. It is also what makes the dots of `.` larger.
- `--fill`: the color under the pattern, white by default.

The patterns have a fixed size on the page, about 4 mm between lines or rows
of dots and 6 mm between diagonal lines, whatever the size of the figure:
matplotlib has no way to enlarge them with the rest. On a pattern, the label of
the bar is on a plate, lower than the bar.

`sampler.py` draws the figure once per style, every pattern with lines of three
widths, one under the other in `plots/sampler.pdf`, each under the options of
`plot.py` that select it.
