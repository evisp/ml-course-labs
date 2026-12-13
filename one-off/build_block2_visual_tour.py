#!/usr/bin/env python3
"""Build block-2-data/visual-tour.ipynb: the hotel bookings, in seventeen pictures.

    python one-off/build_block2_visual_tour.py --out block-2-data

A lecture companion to the Block 2 data notebook. One figure per idea, a title
that states the finding, and under it what we see and, where there is one, what
it means for the models. Every figure is also saved to figures/ as a numbered
PNG for slides.

Descriptive figures use all bookings. Anything that drove a modelling decision
is computed on the training period only, and says so.
"""

import argparse
import json
from pathlib import Path

CELLS = []


def md(text):
    CELLS.append({"kind": "md", "source": text.strip("\n")})


def code(text):
    CELLS.append({"kind": "code", "source": text.strip("\n")})


# ===========================================================================

md("""
# Block 2 · The hotel bookings, in seventeen pictures

119,390 bookings at two hotels in Portugal, a city hotel in Lisbon and a resort
in the Algarve, for stays between July 2015 and August 2017. Two questions run
through Block 2, and both are asked at the moment a booking is made:

* **Group A:** what will this booking pay per night?
* **Group B:** will it be cancelled?

This notebook is the tour, not the analysis. Each figure has a title that says
what it shows, a line on what we see, and, where it matters, what it means for
the models. Every figure is also saved in `figures/` as a numbered PNG.

Figures that describe the data use all bookings. Figures that drove a decision
in the labs use the **training period only**, and say so: a decision made by
looking at validation or test would be a quiet leak.

**Before you start:** `python data/download.py --hotels` from the repository root.
""")

code("""
import sys
sys.path.insert(0, "..")

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import hotels

warnings.filterwarnings("ignore")
pd.set_option("display.width", 120)

SLATE, ACCENT, INK, MUTED = "#3d5a80", "#c05d3e", "#23252b", "#5f636d"
SOFT, PALE, LINE = "#9fb3cc", "#f3ece4", "#cfc6b7"
HOTEL_COLOURS = {"City Hotel": SLATE, "Resort Hotel": ACCENT}
PERIOD_COLOURS = {"train": "#eef1f6", "valid": "#f8ece6", "test": "#f2eee7"}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": LINE,
    "axes.grid": True, "grid.color": "#ece7df", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlecolor": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "font.size": 11, "legend.frameon": False, "figure.dpi": 100,
})

FIGURES = Path("figures")
FIGURES.mkdir(exist_ok=True)


def finish(fig, number, slug, title, subtitle=""):
    \"\"\"Title the figure with its finding, save it for slides, and show it.\"\"\"
    top = 0.80 if subtitle else 0.87
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.text(0.01, 0.985, title, fontsize=15, fontweight="bold", color=INK, va="top")
    if subtitle:
        fig.text(0.01, 0.985 - 0.085 * 5 / fig.get_figheight(), subtitle,
                 fontsize=11, color=MUTED, va="top")
    fig.savefig(FIGURES / f"{number:02d}-{slug}.png", dpi=200, bbox_inches="tight")
    plt.show()


def shade_periods(ax, labels=True):
    \"\"\"Shade the training, validation and test periods on a booking-date axis.\"\"\"
    edges = [pd.Timestamp("2014-03-01"), pd.Timestamp(hotels.SPLIT_DATES[0]),
             pd.Timestamp(hotels.SPLIT_DATES[1]), pd.Timestamp("2017-09-01")]
    for (lo, hi), name in zip(zip(edges, edges[1:]), ("train", "valid", "test")):
        ax.axvspan(lo, hi, color=PERIOD_COLOURS[name], zorder=0)
        if labels:
            ax.text(lo + (hi - lo) / 2, 1.0, name, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=10, color=MUTED, fontweight="bold")


raw = hotels.load_bookings()                    # as published
bookings = hotels.block_2()                     # cleaned, with the split column
train = bookings[bookings["split"] == "train"]  # for anything that drove a decision
rate_train = hotels.daily_rate(train)           # Group A's rows
print(f"as published {len(raw):,}   after cleaning {len(bookings):,}   "
      f"training period {len(train):,}")
""")

# ===========================================================================
md("""
---
## 0 · What one booking is
""")

code("""
example = bookings[(bookings["lead_time"].between(80, 90)) & (bookings["total_nights"] == 4)
                   & (bookings["is_canceled"] == 0)].iloc[0]
booked, arrive = example["booking_date"], example["arrival_date"]
leave = arrive + pd.Timedelta(days=int(example["total_nights"]))

fig, ax = plt.subplots(figsize=(11, 4.9))
ax.set_xlim(-12, 112)
ax.set_ylim(0, 9.3)
ax.axis("off")

# the timeline, drawn as a schematic: a stay is days, a lead time can be months
y = 7.4
ax.plot([0, 100], [y, y], color=LINE, lw=3, zorder=1)
xb, xa, xl = 0, 72, 100
ax.text(112, y - 1.75, "not to scale", ha="right", fontsize=9, color=MUTED, style="italic")
for x, label, when in ((xb, "booking made", booked), (xa, "arrival", arrive),
                       (xl, "departure", leave)):
    ax.scatter([x], [y], s=140, color=SLATE if x == xb else INK, zorder=3)
    ax.text(x, y + 0.75, label, ha="center", fontsize=12, fontweight="bold", color=INK)
    ax.text(x, y - 0.95, when.strftime("%d %b %Y"), ha="center", fontsize=10, color=MUTED)
ax.annotate("", xy=(xa - 1, y + 0.32), xytext=(xb + 1, y + 0.32),
            arrowprops=dict(arrowstyle="<->", color=SLATE, lw=1.6))
ax.text((xb + xa) / 2, y + 0.65, f"lead time: {int(example['lead_time'])} days",
        ha="center", fontsize=11, color=SLATE, fontweight="bold")
ax.annotate("", xy=(xl - 1, y + 0.32), xytext=(xa + 1, y + 0.32),
            arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.4))
ax.text((xa + xl) / 2, y + 0.65, f"stay: {int(example['total_nights'])} nights",
        ha="center", fontsize=11, color=MUTED, fontweight="bold")
ax.text(xb, y - 1.75, "the moment we predict from", ha="center", fontsize=10,
        color=SLATE, style="italic")

known = ["hotel, arrival date, number of nights", "adults, children, babies",
         "room type requested, meal plan", "deposit type, nightly rate (adr)",
         "country, market segment, channel, agent", "special requests, customer type",
         "previous bookings and cancellations"]
later = ["is_canceled  (the Group B answer)", "reservation_status and its date",
         "assigned_room_type", "booking_changes, days_in_waiting_list",
         "required_car_parking_spaces"]
for x0, head, colour, items in ((0, "KNOWN AT BOOKING  ·  may be used", SLATE, known),
                                (55, "FILLED IN LATER  ·  never used", ACCENT, later)):
    ax.add_patch(plt.Rectangle((x0, 0.1), 45, 4.6, facecolor="white", edgecolor=colour, lw=1.8))
    ax.text(x0 + 1.5, 4.15, head, fontsize=10.5, fontweight="bold", color=colour)
    for i, item in enumerate(items):
        ax.text(x0 + 1.5, 3.45 - i * 0.48, item, fontsize=10, color=INK)

finish(fig, 1, "life-of-a-booking",
       "A booking is a promise made on one day about a stay on another",
       "Everything we predict from must be on the left of the line on the day it is made.")
""")

md("""
**What we see.** Every booking has two dates that matter: the day it was made and the
day the guest arrives. This one was made on 16 April 2015 for a four-night stay 81 days
later. Some columns are filled in on the first day; others only after the stay, or after
the cancellation.

**What it means for us.** Both questions are asked on the day the booking is made, so the
models may only use the left box. `hotels.NOT_KNOWN_AT_BOOKING` lists the right one, and
the guard in each lab refuses any feature list that touches it.
""")

# ===========================================================================
md("""
---
## 1 · The shape of the data
""")

code("""
by_arrival = (bookings.groupby([pd.Grouper(key="arrival_date", freq="MS"), "hotel"])
              .size().unstack())

fig, ax = plt.subplots(figsize=(11, 4.2))
for hotel, colour in HOTEL_COLOURS.items():
    ax.plot(by_arrival.index, by_arrival[hotel], color=colour, lw=2.4, label=hotel)
ax.set_ylabel("bookings per arrival month")
ax.legend(loc="upper left")
finish(fig, 2, "bookings-by-arrival",
       "Two hotels, two years of stays, and the city hotel is twice the size",
       "Bookings by month of arrival, July 2015 to August 2017 (all bookings).")

share = bookings["hotel"].value_counts(normalize=True)
print(share.round(3).to_string())
""")

md("""
**What we see.** The city hotel has two bookings in three (66.5%). Its volume swings
with the seasons, from about 1,200 to 4,500 arrivals a month. The resort's barely moves,
staying between roughly 900 and 2,000. As figure 9 shows, the resort's season shows up in
its prices instead.

**What it means for us.** A model sees twice as many city bookings, so an average error
over all bookings is mostly a city error. `hotel` stays among the features, and the labs
check errors by hotel separately.
""")

code("""
by_booked = bookings.groupby(pd.Grouper(key="booking_date", freq="MS"))
monthly = pd.DataFrame({"bookings": by_booked.size(),
                        "mean lead time": by_booked["lead_time"].mean()})

fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True,
                                  gridspec_kw={"height_ratios": [1.3, 1]})
shade_periods(top)
top.bar(monthly.index, monthly["bookings"], width=25, color=SLATE)
top.set_ylabel("bookings made")
shade_periods(bottom, labels=False)
bottom.plot(monthly.index, monthly["mean lead time"], color=ACCENT, lw=2.4, marker="o", ms=3)
bottom.set_ylabel("mean lead time (days)")
finish(fig, 3, "bookings-by-booking-date",
       "We split by the day the booking was made, and the edges are thin for a reason",
       "Bookings by month they were made, with the three periods. Only stays from Jul 2015 "
       "to Aug 2017 are in the data.")

by_split = bookings.groupby("split").agg(bookings=("lead_time", "size"),
                                         mean_lead=("lead_time", "mean"))
print(by_split.reindex(["train", "valid", "test"]).round(1).to_string())
""")

md("""
**What we see.** Training is everything booked before October 2016 (77,385 bookings),
validation the next three months (14,770), and test 2017 (26,409). The bars thin out at
both ends for a reason. The data only holds stays from July 2015 to August 2017, so a
booking made in 2014 is only here if it was made far ahead, and one made in summer 2017
only if the stay was soon. The mean lead time falls from 121 days in training to 97 in
validation and 61 in test.

**What it means for us.** The three periods differ in kind, not just in date: test
bookings are short-lead by construction. Short-lead bookings cancel less (figure 13), so
test will cancel less (figure 12), and a model's score will move for reasons that have
nothing to do with the model.
""")

code("""
cols = list(raw.columns)
copies = raw.groupby(cols, dropna=False)["hotel"].transform("size")
bands = pd.cut(copies, [0, 1, 2, 5, 20, 1000], labels=["unique", "2", "3–5", "6–20", "21+"])
twin_rows = raw.assign(band=bands)
summary = twin_rows.groupby("band", observed=True).agg(
    rows=("hotel", "size"), cancelled=("is_canceled", "mean"))

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
left.bar(summary.index.astype(str), summary["rows"], color=[SOFT] + [SLATE] * 4)
left.set_title("bookings, by how many identical copies")
left.set_xlabel("identical rows in the group")
left.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
right.bar(summary.index.astype(str), summary["cancelled"], color=[SOFT] + [ACCENT] * 4)
right.set_title("share cancelled")
right.set_xlabel("identical rows in the group")
right.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
finish(fig, 4, "twins",
       "A third of the rows have an exact twin",
       "Every column identical. Probably one row per room in a group booking; the data "
       "has no booking number to tell.")

twins = copies > 1
print(f"rows with a twin: {twins.sum():,} ({twins.mean():.0%})   extra copies: "
      f"{raw.duplicated().sum():,}   largest group: {copies.max()}")
print(f"twins cancelled {raw.loc[twins, 'is_canceled'].mean():.0%}   "
      f"unique rows cancelled {raw.loc[~twins, 'is_canceled'].mean():.0%}")
print("twins by market segment:",
      raw.loc[twins, "market_segment"].value_counts(normalize=True).round(2).head(3).to_dict())
key = [c for c in bookings.columns if c != "split"]
spread = bookings.groupby(key, dropna=False)["split"].nunique()
print(f"twin groups split across two periods: {(spread > 1).sum()}")
""")

md("""
**What we see.** 40,165 rows (34%) have at least one identical twin: 31,994 extra
copies in all, and one group of 180 identical rows. Twins are mostly group and offline
agency bookings, and they cancel far more often: 58% against 26% for unique rows. No
group of twins is split across two periods, because twins share a booking date.

**What it means for us.** We keep them. A twin is most likely another room in the same
group booking, not a recording error, and they cannot leak from training into
validation. But a group of 180 rooms counts 180 times, both in fitting and in the score.
That is worth discussing: should one group booking count as one booking, or as many?
""")

# ===========================================================================
md("""
---
## 2 · Who books, and how
""")

code("""
top = bookings["country"].value_counts(normalize=True).head(12)[::-1]

fig, ax = plt.subplots(figsize=(11, 4.6))
colours = [ACCENT if c == "PRT" else SLATE for c in top.index]
ax.barh(top.index, top.values, color=colours)
for y, v in enumerate(top.values):
    ax.text(v + 0.004, y, f"{v:.1%}", va="center", fontsize=9.5, color=MUTED)
ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_xlabel("share of all bookings")
finish(fig, 5, "countries",
       "Four bookings in ten come from Portugal",
       f"The twelve commonest countries of {bookings['country'].nunique()} (all bookings).")
print(f"top 12 cover {bookings['country'].value_counts(normalize=True).head(12).sum():.0%}")
""")

md("""
**What we see.** Portugal alone is 40.6% of bookings, four times Britain (10.2%), the
next country. The twelve commonest countries cover 88% of bookings; the other 165 share
the rest.

**What it means for us.** Country carries a strong signal (Portuguese bookings cancel
60% of the time, British ones 17%), but most of its 177 values are too rare to learn
from. Figure 17 shows how the labs handle that.
""")

code("""
seg = bookings["market_segment"].value_counts(normalize=True)[::-1]
chan = bookings["distribution_channel"].value_counts(normalize=True)[::-1]

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, s, title in ((left, seg, "market segment: who the booking is for"),
                     (right, chan, "distribution channel: how it arrived")):
    ax.barh(s.index, s.values, color=SLATE)
    for y, v in enumerate(s.values):
        ax.text(v + 0.005, y, f"{v:.0%}", va="center", fontsize=9.5, color=MUTED)
    ax.set_title(title)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
finish(fig, 6, "segments-and-channels",
       "Most bookings come through travel agents, not the hotel",
       "Share of all bookings by market segment and by distribution channel.")
""")

md("""
**What we see.** Almost half the bookings are made by online travel agents, and 82%
arrive through an agent or tour operator. Only one in ten comes directly to the hotel.
Groups are 17%.

**What it means for us.** The agent is often the one who books, so `agent` is a feature,
with 273 different values. The 1% of complementary bookings are guests who stay for free,
and they reappear in figure 8.
""")

code("""
bins = np.r_[0, np.unique(np.round(np.logspace(0, np.log10(740), 32)))]

fig, ax = plt.subplots(figsize=(11, 4.2))
for hotel, colour in HOTEL_COLOURS.items():
    lead = bookings.loc[bookings["hotel"] == hotel, "lead_time"] + 1
    ax.hist(lead, bins=bins + 1, histtype="step", lw=2.2, color=colour, label=hotel,
            weights=np.ones(len(lead)) / len(lead))
ax.set_xscale("log")
ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v - 1:.0f}"))
ax.set_xticks([1, 2, 8, 31, 91, 181, 366, 731])
ax.set_xlabel("days booked ahead (log scale)")
ax.set_ylabel("share of the hotel's bookings")
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.legend()
finish(fig, 7, "lead-time",
       "Bookings arrive from the same day to two years ahead",
       "Days between booking and arrival, by hotel, on a log scale (all bookings).")

lead = bookings["lead_time"]
print(f"same day: {(lead == 0).mean():.1%}   within a week: {(lead <= 7).mean():.1%}   "
      f"median: {lead.median():.0f} days   over a year: {(lead > 365).mean():.1%}")
print(bookings.groupby("hotel")["lead_time"].median().to_string())
""")

md("""
**What we see.** 5.1% of bookings are made for the same day and 16.2% within a week, but
the median booking is made 70 days ahead (74 at the city hotel, 58 at the resort), and
2.7% more than a year ahead. The resort gets twice as many same-day bookings. On a log
scale the shape is smooth; on an ordinary one it would be a spike against the left edge.

**What it means for us.** Lead time is spread over a hundredfold range. For Group B that
matters, because cancellation rises evenly on this log scale (figure 13), which is why
the cancellation lab uses the log of lead time.
""")

# ===========================================================================
md("""
---
## 3 · The nightly rate (Group A)
""")

code("""
adr = bookings["adr"]
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.hist(adr[adr <= 400], bins=np.arange(0, 402, 5), color=SLATE)
ax.axvspan(-6, 1, color=ACCENT, alpha=0.15)
ax.axvline(adr.median(), color=ACCENT, ls="--", lw=1.6)
ax.text(adr.median() + 4, ax.get_ylim()[1] * 0.92, f"median €{adr.median():.0f}",
        color=ACCENT, fontsize=10)
ax.text(4, ax.get_ylim()[1] * 0.62, f"€0 a night:\\n{(adr == 0).sum():,} bookings",
        color=ACCENT, fontsize=10)
ax.set_xlim(-6, 402)
ax.set_xlabel("nightly rate (EUR)")
ax.set_ylabel("bookings")
finish(fig, 8, "rate",
       "Half the bookings pay €95 a night or less, and some pay nothing",
       f"Average daily rate (adr), all cleaned bookings. {(adr > 400).sum()} bookings above €400 "
       f"are off the chart, the highest €{adr.max():,.0f}. Group A keeps €1 to €1,000.")

print(f"median €{adr.median():.0f}   mean €{adr.mean():.0f}   over €300: {(adr > 300).sum():,}   "
      f"over €1,000: {(adr > 1000).sum()}  (max €{adr.max():,.0f})")
print("who pays €0:", bookings.loc[adr == 0, "market_segment"].value_counts().head(4).to_dict())
""")

md("""
**What we see.** The median booking pays €95 a night and the mean is €103, pulled up by
a long tail. 1,165 bookings pay €0, most of them complementary stays and some group and
agency bookings. One booking records €5,400 a night.

**What it means for us.** Group A keeps rates from €1 to €1,000. A €0 night is a gift,
not a price, and €5,400 is almost certainly a mistake. Because of the skew, Group A
measures error as an average in euros, which a few expensive bookings cannot dominate.
""")

code("""
season = rate_train.pivot_table(index="arrival_month", columns="hotel",
                                values="target", aggfunc="mean")
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

fig, ax = plt.subplots(figsize=(11, 4.2))
for hotel, colour in HOTEL_COLOURS.items():
    ax.plot(season.index, season[hotel], color=colour, lw=2.6, marker="o", label=hotel)
    lo, hi = season[hotel].idxmin(), season[hotel].idxmax()
    ax.annotate(f"{season.loc[hi, hotel] / season.loc[lo, hotel]:.1f}× from "
                f"{months[lo - 1]} to {months[hi - 1]}",
                (hi, season.loc[hi, hotel]), xytext=(10, 8), textcoords="offset points",
                color=colour, fontsize=10, fontweight="bold")
ax.set_xticks(range(1, 13), months)
ax.set_ylabel("mean nightly rate (EUR)")
ax.legend(loc="upper left")
finish(fig, 9, "season-by-hotel",
       "The resort's prices swing 3.8× over the year, the city's only 1.4×",
       "Mean nightly rate by arrival month, training period only.")
print(season.round(1).T.to_string())
""")

md("""
**What we see.** The resort's mean rate climbs from €47 in November to €177 in August,
3.8 times. The city hotel's moves from €80 in January to €112 in September, 1.4 times.
The two lines cross in June.

**What it means for us.** "August" means one thing at the resort and another in the
city. A linear model with a single coefficient for August has to be wrong about at least
one of them, so Group A builds `hotel_month`, one season per hotel. Trees find the same
thing without being told, and the rate lab's last section measures exactly that.
""")

code("""
rooms = rate_train.groupby(["reserved_room_type", "hotel"])["target"].agg(["mean", "size"])
rooms = rooms[rooms["size"] >= 50]["mean"].unstack()

fig, ax = plt.subplots(figsize=(11, 4.2))
x = np.arange(len(rooms))
for i, (hotel, colour) in enumerate(HOTEL_COLOURS.items()):
    ax.bar(x + (i - 0.5) * 0.38, rooms[hotel], width=0.38, color=colour, label=hotel)
ax.set_xticks(x, rooms.index)
ax.set_xlabel("room type requested (letters as recorded; rooms with fewer than 50 bookings left out)")
ax.set_ylabel("mean nightly rate (EUR)")
ax.legend(loc="upper left")
finish(fig, 10, "room-types",
       "The same room letter is a different room in each hotel",
       "Mean nightly rate by room type requested, training period only.")
print(rooms.round(1).to_string())
""")

md("""
**What we see.** Where both hotels use a letter, the city charges more for it: A is
€93 against €75, D €126 against €99, G €212 against €163. Some letters exist in only
one hotel: B in the city, C and H at the resort.

**What it means for us.** A room letter only means something together with the hotel.
Group A builds `hotel_room` from the two.
""")

code("""
kids = rate_train["children"].fillna(0) + rate_train["babies"]
adults = rate_train.groupby(rate_train["adults"].clip(1, 4))["target"].agg(["mean", "size"])
children = rate_train.groupby(kids.clip(upper=3))["target"].agg(["mean", "size"])

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, table, labels, title in (
        (left, adults, ["1", "2", "3", "4+"], "by adults"),
        (right, children, ["0", "1", "2", "3+"], "by children and babies")):
    ax.bar(labels[:len(table)], table["mean"], color=SLATE)
    for i, (m, n) in enumerate(zip(table["mean"], table["size"])):
        ax.text(i, m + 3, f"€{m:.0f}", ha="center", fontsize=10, color=INK)
        ax.text(i, 6, f"{n:,}", ha="center", fontsize=8.5, color="white")
    ax.set_title(title)
left.set_ylabel("mean nightly rate (EUR)")
finish(fig, 11, "party-size",
       "The rate climbs with the size of the party, children included",
       "Mean nightly rate, training period only. White numbers are bookings in each bar.")
print(adults.round(1).to_string(), end="\\n\\n")
print(children.round(1).to_string())
""")

md("""
**What we see.** A second adult adds only €15 (a double room is the norm), but a third
adds €48 and a fourth €58 more. The first child adds €38, nearly as much as a third
adult. The last bar of each chart rests on very few bookings: 37 and 63.

**What it means for us.** Children and babies behave alike and babies alone are rare,
so both labs combine them into one column, `kids`.
""")

# ===========================================================================
md("""
---
## 4 · Cancellation (Group B)
""")

code("""
by_month = bookings.groupby(pd.Grouper(key="booking_date", freq="MS"))["is_canceled"].agg(
    ["mean", "size"])
by_month = by_month[by_month["size"] >= 100]

fig, ax = plt.subplots(figsize=(11, 4.2))
shade_periods(ax)
ax.plot(by_month.index, by_month["mean"], color=ACCENT, lw=2.4, marker="o", ms=3.5)
for name in ("train", "valid", "test"):
    part = bookings[bookings["split"] == name]
    mid = part["booking_date"].min() + (part["booking_date"].max() - part["booking_date"].min()) / 2
    ax.text(mid, 0.06, f"{part['is_canceled'].mean():.1%}", ha="center", fontsize=12,
            fontweight="bold", color=INK)
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_ylabel("share later cancelled")
finish(fig, 12, "cancellation-over-time",
       "The share cancelled moves over time, so a score needs a reference",
       "Share of each month's bookings later cancelled, by the month they were made "
       "(months with at least 100 bookings). Bold: each period's share.")
""")

md("""
**What we see.** Bookings made in 2014 were cancelled most of the time; through 2016
the share settles around 35%; in 2017 it falls, to about 16% by August. Over whole
periods: 38.6% in training, 39.9% in validation, 31.8% in test. Part of the fall is
figure 3 again: late bookings in this data are short-lead, and short-lead bookings are
cancelled less.

**What it means for us.** A PR AUC of 0.40 is what guessing scores in validation, but it
would show real skill in a period where only 30% cancel. So Group B reports **lift**, the
PR AUC divided by the share cancelled, alongside PR AUC. Lift is 1.00 for guessing,
whatever the period.
""")

code("""
edges = [-1, 7, 30, 90, 180, 365, 800]
labels = ["0–7", "8–30", "31–90", "91–180", "181–365", "366+"]
band = pd.cut(train["lead_time"], edges, labels=labels)
table = train.groupby([band, "hotel"], observed=True)["is_canceled"].mean().unstack()

fig, ax = plt.subplots(figsize=(11, 4.2))
x = np.arange(len(table))
for i, (hotel, colour) in enumerate(HOTEL_COLOURS.items()):
    ax.bar(x + (i - 0.5) * 0.38, table[hotel], width=0.38, color=colour, label=hotel)
ax.set_xticks(x, labels)
ax.set_xlabel("days booked ahead")
ax.set_ylabel("share cancelled")
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.legend(loc="upper left")
finish(fig, 13, "cancellation-by-lead-time",
       "The further ahead the booking, the likelier it is cancelled",
       "Share cancelled by lead time, training period only. The bands get wider "
       "to the right, as on a log scale.")
print(table.round(3).T.to_string())
""")

md("""
**What we see.** At the city hotel, a booking made within a week is cancelled 13% of the
time and one made over a year ahead 71%. At the resort, 6% and 47%. The city cancels
more at every lead time.

**What it means for us.** The bands roughly double in width from left to right, and the
share cancelled climbs by a similar step each time, so the rise is close to a straight
line in the *logarithm* of lead time. A logistic model can only draw straight lines, so
Group B hands it `log_lead`.
""")

code("""
by_deposit = train.groupby("deposit_type")["is_canceled"].agg(["mean", "size"])
refund = train["deposit_type"] == "Non Refund"
traits = pd.DataFrame({
    "non-refundable": [(train.loc[refund, "country"] == "PRT").mean(),
                       (train.loc[refund, "market_segment"] == "Groups").mean(),
                       (train.loc[refund, "lead_time"] > 180).mean()],
    "all other bookings": [(train.loc[~refund, "country"] == "PRT").mean(),
                           (train.loc[~refund, "market_segment"] == "Groups").mean(),
                           (train.loc[~refund, "lead_time"] > 180).mean()],
}, index=["from Portugal", "group bookings", "booked over 180 days ahead"])

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 1.3]})
left.bar(by_deposit.index, by_deposit["mean"],
         color=[SLATE if d != "Non Refund" else ACCENT for d in by_deposit.index])
for i, (m, n) in enumerate(zip(by_deposit["mean"], by_deposit["size"])):
    left.text(i, m + 0.02, f"{m:.0%}", ha="center", fontsize=11, fontweight="bold", color=INK)
    left.text(i, 0.04, f"{n:,}", ha="center", fontsize=9, color="white")
left.set_ylim(0, 1.12)
left.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
left.set_title("share cancelled, by deposit type")

y = np.arange(len(traits))
right.barh(y + 0.2, traits["non-refundable"], height=0.38, color=ACCENT, label="non-refundable")
right.barh(y - 0.2, traits["all other bookings"], height=0.38, color=SOFT, label="all other bookings")
for i in range(len(traits)):
    for dy, col in ((0.2, "non-refundable"), (-0.2, "all other bookings")):
        right.text(traits[col].iloc[i] + 0.015, i + dy, f"{traits[col].iloc[i]:.0%}",
                   va="center", fontsize=9.5, color=MUTED)
right.set_yticks(y, traits.index)
right.invert_yaxis()
right.set_xlim(0, 1.12)
right.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
right.set_title("who the non-refundable bookings are")
right.legend(loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=2)
finish(fig, 14, "non-refundable",
       "Non-refundable bookings are cancelled almost every time",
       "Training period only. White numbers are bookings in each bar.")
print(by_deposit.round(3).to_string(), end="\\n\\n")
print(traits.round(3).to_string())
""")

md("""
**What we see.** 99.3% of the 11,228 non-refundable bookings in training were cancelled,
against 28% without a deposit. They are a group of their own: 96% from Portugal (36% of
the others), 62% group bookings (12%), and 62% made more than 180 days ahead (21%).

**What it means for us.** A non-refundable booking that is almost always cancelled is
probably not a guest changing their mind. It looks more like blocks of rooms held for
agencies and released later, though the data cannot confirm it. The deposit type is known
at booking, so the models may use it, and they find it easily. The cancellation lab's
section 8 shows how much of a model's score comes from these bookings alone.
""")

code("""
canceller = bookings["previous_cancellations"] > 0
by_month = canceller.groupby(bookings["booking_date"].dt.to_period("M")).agg(["mean", "size"])
by_month = by_month[by_month["size"] >= 100]
by_month.index = by_month.index.to_timestamp()

fig, ax = plt.subplots(figsize=(11, 4.2))
shade_periods(ax)
ax.bar(by_month.index, by_month["mean"], width=25, color=ACCENT)
for name in ("train", "valid", "test"):
    part = bookings[bookings["split"] == name]
    mid = part["booking_date"].min() + (part["booking_date"].max() - part["booking_date"].min()) / 2
    flag = part["previous_cancellations"] > 0
    ax.text(mid, by_month["mean"].max() * 0.9, f"{flag.mean():.1%}", ha="center", fontsize=12,
            fontweight="bold", color=INK)
    ax.text(mid, by_month["mean"].max() * 0.8, f"they cancel {part.loc[flag, 'is_canceled'].mean():.0%}",
            ha="center", fontsize=10, color=MUTED)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_ylabel("share with a previous cancellation")
finish(fig, 15, "previous-cancellers",
       "Guests who cancelled before were common early on, then almost vanish",
       "Share of each month's bookings from a guest with a previous cancellation, "
       "by booking month. Bold: each period's share, and how often those guests cancel.")

for name in ("train", "valid", "test"):
    part = bookings[bookings["split"] == name]
    flag = part["previous_cancellations"] > 0
    print(f"{name:5s}  {flag.sum():6,} previous cancellers ({flag.mean():5.1%})   "
          f"they cancel {part.loc[flag, 'is_canceled'].mean():.0%}")
""")

md("""
**What we see.** In training, 7.9% of bookings come from a guest who had cancelled
before, and 96% of those cancel again. They cluster in late 2014, early 2015 and autumn
2015. In validation they are 0.6% of bookings, and only 25% of them cancel; in test,
1.0% and 14%.

**What it means for us.** A pattern can be strong in training and expire afterwards.
In the cancellation lab, the forest leans on this column while fitting, but shuffling it
on validation costs almost nothing: by then there is almost nobody to apply it to. That
is what drift looks like, and only a split by date shows it.
""")

# ===========================================================================
md("""
---
## 5 · The traps
""")

code("""
status = pd.crosstab(bookings["reservation_status"], bookings["is_canceled"])
status.columns = ["not cancelled", "cancelled"]
parking = bookings.groupby(bookings["required_car_parking_spaces"].clip(upper=1))[
    "is_canceled"].agg(["mean", "size"])
parking.index = ["no parking space", "a parking space"]

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
left.imshow(status.values > 0, cmap=plt.matplotlib.colors.ListedColormap(["white", PALE]),
            aspect="auto")
for i in range(status.shape[0]):
    for j in range(status.shape[1]):
        v = status.values[i, j]
        left.text(j, i, f"{v:,}", ha="center", va="center", fontsize=13,
                  fontweight="bold" if v else "normal", color=INK if v else LINE)
left.set_xticks(range(2), status.columns)
left.set_yticks(range(len(status)), status.index)
left.grid(False)
left.set_title("reservation_status  against  is_canceled")

right.bar(parking.index, parking["mean"], color=[SLATE, ACCENT])
for i, (m, n) in enumerate(zip(parking["mean"], parking["size"])):
    right.text(i, m + 0.015, f"{m:.1%}", ha="center", fontsize=12, fontweight="bold", color=INK)
    right.text(i, max(m, 0.03) + 0.07, f"{n:,} bookings", ha="center", fontsize=9, color=MUTED)
right.set_ylim(0, 0.6)
right.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
right.set_title("share cancelled, by parking")
finish(fig, 16, "leaks",
       "Two columns that already know the answer",
       "All bookings. Both are filled in after the booking is made, so neither may be used.")
print(status.to_string(), end="\\n\\n")
print(parking.round(3).to_string())
""")

md("""
**What we see.** `reservation_status` *is* the answer: every "Canceled" and "No-Show" is
a cancellation, and every "Check-Out" is not. Less obviously, not one of the 7,393
bookings with a parking space was cancelled, against 39.7% of the rest.

**What it means for us.** Both are filled in after the outcome. The parking space is
assigned when the guest arrives, so a cancelled booking never gets one. A model using
either would score close to perfectly and be useless on the day a booking is made. The
status is an obvious leak; the parking one was only found by counting. Both are in
`hotels.NOT_KNOWN_AT_BOOKING`.
""")

code("""
fig, ax = plt.subplots(figsize=(11, 4.2))
for column, colour in (("agent", SLATE), ("country", ACCENT), ("company", SOFT)):
    counts = train[column].value_counts()
    counts = counts.drop("none", errors="ignore")
    cover = counts.cumsum() / counts.sum()
    ax.plot(np.arange(1, len(cover) + 1), cover.values, color=colour, lw=2.4,
            label=f"{column}: {len(counts)} values")
    kept = (counts >= 30).sum()
    ax.scatter([kept], [cover.iloc[kept - 1]], color=colour, s=50, zorder=3)
    offset = {"country": (-10, 8), "agent": (8, -18), "company": (8, -16)}[column]
    ax.annotate(f"{kept} with 30+ bookings", (kept, cover.iloc[kept - 1]),
                xytext=offset, textcoords="offset points", fontsize=9.5, color=colour,
                ha="right" if column == "country" else "left")
ax.set_xscale("log")
ax.set_xticks([1, 3, 10, 30, 100, 300], ["1", "3", "10", "30", "100", "300"])
ax.set_xlabel("the most common values, counted from the top (log scale)")
ax.set_ylabel("share of bookings covered")
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.legend(loc="lower right")
finish(fig, 17, "long-tails",
       "A few dozen agents and countries cover almost every booking",
       "Training period only, leaving out bookings with no agent or company. "
       "Dots: values with at least 30 bookings, the ones the labs keep.")

for column in ("agent", "country", "company"):
    counts = train[column].value_counts().drop("none", errors="ignore")
    kept = counts[counts >= 30]
    print(f"{column:8s} {len(counts):4d} values   {len(kept):3d} with 30+ bookings, "
          f"covering {kept.sum() / counts.sum():.1%}   "
          f"none: {(train[column] == 'none').mean():.0%}")
""")

md("""
**What we see.** In training, 119 of the 273 agents have at least 30 bookings, and
together they cover 98% of the bookings that have an agent. For countries, 54 of 160
cover 99%. Companies are different: 95% of bookings have none, and the 21 companies with
30 or more cover only two thirds of the rest.

**What it means for us.** Both labs group every value with fewer than 30 training
bookings into one "rare" value (`min_frequency=30`), so no coefficient or split is learned
from a handful of rows. `agent` and `country` are kept that way; `company` is dropped.
""")

# ===========================================================================
md("""
---
## 6 · From what we saw to what we decided

| What we saw | Figure | What we decided |
|---|:-:|---|
| Some columns are only filled in after the booking | 1, 16 | only columns known at booking; a guard refuses the rest |
| The periods differ in lead time and in the share cancelled | 3, 12 | split by booking date; Group B reports lift alongside PR AUC |
| A third of the rows are twins, never across two periods | 4 | keep them, and discuss whether a group should count once |
| The city hotel is two thirds of the data | 2 | `hotel` stays a feature; errors are checked by hotel |
| The rate is skewed, with €0 nights and one €5,400 | 8 | Group A keeps €1 to €1,000 and measures error in euros |
| Season and room letters mean different things per hotel | 9, 10 | Group A builds `hotel_month` and `hotel_room` |
| Children and babies behave alike | 11 | both labs use `kids` |
| Cancellation climbs evenly on a log scale of lead time | 7, 13 | Group B uses `log_lead` |
| Non-refundable bookings are cancelled 99% of the time | 14 | kept, and the cancellation lab checks the model without them |
| A strong pattern in training can expire | 15 | kept, and a reason to always validate on a later period |
| Agents and countries have long tails | 5, 17 | values under 30 bookings are grouped; `company` is dropped |

### Three questions for discussion

1. A group booking of 180 rooms appears as 180 identical rows. Should it count as one
   booking or as 180, when we fit a model and when we score it?
2. Is a cancelled non-refundable booking a loss for the hotel at all? What would the
   hotel actually want a cancellation model to find?
3. Previous cancellers cancel 96% of the time in training and 14% in test. Would you
   keep the column? What would you watch for if the model were in use?
""")


# ===========================================================================


def notebook(cells):
    out = []
    for i, c in enumerate(cells):
        base = {"id": f"cell-{i:02d}", "metadata": {},
                "source": c["source"].splitlines(keepends=True)}
        if c["kind"] == "md":
            out.append({"cell_type": "markdown", **base})
        else:
            out.append({"cell_type": "code", "execution_count": None, "outputs": [], **base})
    return {"cells": out,
            "metadata": {"kernelspec": {"display_name": "Python 3",
                                        "language": "python", "name": "python3"},
                         "language_info": {"name": "python", "version": "3.11"}},
            "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="block-2-data")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "visual-tour.ipynb"
    path.write_text(json.dumps(notebook(CELLS), indent=1), encoding="utf-8")
    figures = sum(1 for c in CELLS if c["kind"] == "code" and "finish(fig," in c["source"])
    print(f"wrote {path}  ({len(CELLS)} cells, {figures} figures)")


if __name__ == "__main__":
    main()
