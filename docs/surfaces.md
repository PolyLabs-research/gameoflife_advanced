# Surfaces

A grid is a sheet of `width` x `height` cells. Its **surface** is how the sides of that sheet are
joined up. There are nine to choose from:

- in the app: **Surface** in the settings panel, then Apply;
- in a config: `surface = "klein"` under `[grid]`;
- on the command line: `ui --surface klein`, `autorun --surface klein`.

A config that names no surface keeps what `wrap` says, a torus or a flat plane.

![Three species on each of the nine surfaces](images/surfaces.png)

## One rule: a cell is one unit

The cell is the unit of length, the smallest there is: a Planck length, if you like. So every cell
is the same size on every surface, and none is ever stretched, cut or folded. A surface is then
nothing but a list of which side of which cell is joined to which, and the update rule does not
know which surface it is on. Two things follow.

- **Curvature sits at corners.** Cells that cannot stretch can only bend a surface where fewer
  cells meet at a corner than on a flat sheet (4 squares, 6 triangles or 3 hexagons), or more.
- **Some sizes are impossible.** A surface that needs a fold can only fold between two cells. Where
  a size does not allow that, it is refused with the reason, never rounded.

## The nine

| `surface` | How the sheet is joined | Edges | Sides | Euler's number | Curved corners |
| --- | --- | --- | --- | --- | --- |
| `plane` | not at all | 1 | 2 | 1 | none |
| `cylinder` | left to right | 2 | 2 | 0 | none |
| `mobius` | left to right, upside down | 1 | **1** | 0 | none |
| `torus` | left to right, top to bottom | 0 | 2 | 0 | none |
| `klein` | as the torus, with left to right upside down | 0 | **1** | 0 | none |
| `sphere` | left to right; the top and the bottom each folded shut on itself | 0 | 2 | 2 | 4, where half as many cells meet |
| `projective` | both pairs, each the other way round | 0 | **1** | 1 | 2, where half as many cells meet |
| `double-torus` | two tori side by side, joined through a door | 0 | 2 | -2 | 2, where twice as many cells meet |
| `hyperbolic` | no sheet: a round patch of the hyperbolic plane | 1 | 2 | 1 | every corner: one cell too many |

**Why these.** The first five are flat everywhere, and there are no others: a flat surface that goes on
without an edge, as the plane, the cylinder and the Möbius strip would if the sheet were endless,
is one of these five. A closed surface (one with no edge, and finite) that is positively curved on
the whole is a sphere or a projective plane, and there is no third. All the other closed surfaces,
and there are endlessly many, are negatively curved on the whole: the double torus is the first of
those with two sides. The hyperbolic plane is negative curvature spread evenly over every corner
instead of gathered at two.

**The double torus.** The left half of the sheet is one torus and the right half the other. Each
has a cut across its middle, the door, and what goes into one door comes out of the other.

**The hyperbolic plane.** 5 squares meet at each corner, or 7 triangles, or 4 hexagons. `width` x
`height` is only the number of cells: the patch is that many, the nearest to the middle one. The
number of cells within a distance grows exponentially with it, so however large the patch, a good
part of it is at the edge.

**The sphere** is a pillowcase rather than a ball: flat but for its four corners. A ball with
three cells at every corner cannot be made of hexagons alone: it takes exactly twelve pentagons, as
on a football, and a different sheet. That one is not here.

## What happens on them

Conway's Life (`B3/S23`), one glider heading down and to the right, 50 x 50 squares, from each of
100 starting places 5 cells apart. (Headed another way, more of them can end at a curved corner, on
the double torus too.)

| Surface | What becomes of the glider |
| --- | --- |
| plane, cylinder, Möbius strip | it reaches an edge and is left as a block |
| torus | back where it started after 200 generations, always |
| Klein bottle | after 400: the first time round it comes back as its mirror image |
| sphere | after 400 from 80 places; from the other 20 it runs into a curved corner and dies |
| projective plane | after 400 from 90 places; from the other 10 it dies at a curved corner |
| double torus | after 200 from the 60 places that miss the door; after 400, by way of the other torus, from the 40 that go through it |

On a patch of the hyperbolic plane Conway's rule soon comes to rest, and that is the edge's doing:
79% of the squares in a patch of 50 x 50 are short of neighbours. With no edge it keeps going, given
room and a start that is neither too sparse nor too dense. On `closed-hyperbolic` surfaces (below)
of 330 to 14,400 squares, eight soups at each of seven sizes, started with 30% of the cells alive,
were all still changing after 2,000 generations, with 27% alive at every size, while every such
soup on a patch of up to 14,400 had settled by generation 130. On 90 squares or fewer they all came
to rest, and so did those started with 5% or 60% alive on 3,720. (An earlier version of this page
put the rest down to a square's 12 neighbours there. That was a guess, and wrong.)
`B34/S23`, `B35/S345` and `B345/S23` keep going on the patch too, thinner than without the edge.

## One more, for experiments: `closed-hyperbolic`

Most of a hyperbolic patch is at its edge or near it, so what is measured on one is mostly the
edge's doing. `closed-hyperbolic` is the same tiling (5 squares, 7 triangles or 4 hexagons at every
corner) wrapped up so that it has no edge anywhere. It has two sides, is in one piece, and has one
hole more for every 10 squares, 28 triangles or 4 hexagons. Every cell is like every other, as on
a torus. The app does not offer it, having no way to draw it; `census`, `sweep` and `damage` do.

`width` x `height` is only the number of cells, and only some numbers are possible:
`core.closed_hyperbolic.closed_sizes(shape, triangle_mode, at_most)` lists the ones known here, up
to 100,000. For squares: 30, 40, 90, 330, 900, 1280, 1710, 3720, 3750, 6090, 8610, 14400, 14700,
18750, 19800 and seven larger. For triangles: 56 (Klein's quartic), 168, 364, 3276, 4060, 10752,
11480, 13244, 19208 and three larger. For hexagons there are 79, from 12 to 97,920. Any other number
is refused, and the message names the nearest ones.

Being closed, it is like the endless plane only so far out. `plane_like_steps(shape, cells,
triangle_mode)` says how many steps, from neighbour to neighbour: for that many generations each
cell does exactly what it would do on the plane. The number is small and does not grow steadily with
the size: 4 for 3,720 squares, 3 for 8,610, 4 for 19,800.

## Neighbours

Two cells are neighbours when they touch, as on any grid here: at a side or a corner for squares
and edge+vertex triangles, at a side for hexagons and edge triangles. Each counts once, however
many places it touches in, and a cell is never its own neighbour. So where corners count, the cells
at a curved corner have fewer neighbours than the rest (6 for a square at a corner of the sphere) or
more (12 at a corner of the double torus).

In the app and on the command line rules name counts up to what an ordinary cell has. That is the
lattice's usual number everywhere but on `hyperbolic` and `closed-hyperbolic`, where a square has 12
neighbours and an edge+vertex triangle 15 (hexagons and edge triangles keep their 6 and 3).

## Sizes

The smallest is the smallest sheet on which no two cells meet in two separate places. For triangles
it is given for the edge neighbourhood, then for edge+vertex.

| `surface` | Squares | Triangles | Hexagons |
| --- | --- | --- | --- |
| `plane` | any | any | any |
| `cylinder` | from 3 x 1 | even width, from 4 x 1; 6 x 1 | even width, from 4 x 1 |
| `mobius` | from 3 x 1 | both even or both odd, from 2 x 1; 5 x 1 | **odd** width, from 3 x 1 |
| `torus` | from 3 x 3 | both even, from 4 x 2; 6 x 4 | even width, from 4 x 3 |
| `klein` | from 3 x 3 | both even, from 2 x 2; 6 x 4 | from 3 x 3 |
| `sphere` | even width, from 4 x 2 | width divides by 4, from 4 x 1; 8 x 2 | impossible |
| `projective` | from 3 x 3 | both even, from 2 x 2; 6 x 4 | impossible |
| `double-torus` | from 8 x 3 | both even, from 8 x 2; 16 x 4 | even width, from 8 x 3 |
| `hyperbolic` | any | any | any |

Hexagons cannot make the sphere or the projective plane this way because the only points a sheet
of them can be turned halfway round about, which is what a fold is, are the middles of its cells
and of its sides.

## What is drawn

- **2D.** The flat sheet, with a mark along every side that is joined to somewhere else. Sides that
  are joined have the same colour and shade, so a like shade is the same place: on a torus the left
  and right edges run from dark to light the same way, on a Klein bottle opposite ways. A grey
  line is a real edge. A white dot is a curved corner, wherever on the sheet it appears.
- **The hyperbolic plane** is drawn in the Poincaré disc. Its cells are all the same size; the
  picture shrinks the far ones. Clicking edits them as on any grid.
- **3D** (`V`). The surface itself, in space. It is a picture: only the flat plane and the cylinder
  are to scale. The Klein bottle has to pass through its own side, and so does the projective
  plane, which is drawn as Boy's surface. There is no 3D view of the hyperbolic plane: no smooth
  surface in space is a true copy of it (Hilbert, 1901).

## How each is known to be right

- **By counting.** Corners, minus sides, plus cells is Euler's number. With the number of edges
  and whether the surface has one side or two, it settles which surface a joined sheet is.
  `core.surfaces.topology` counts them, and the tests check every surface against the table above.
  The curvature adds up as it must: 180 degrees missing at each of the sphere's four corners is 720
  in all, 360 for each unit of Euler's number.
- **Against the plain torus.** Life on a Klein bottle is Life on a torus twice as wide, started with
  the sheet and beside it the sheet upside down. The tests run both and compare every cell of every
  generation; likewise the Möbius strip on a cylinder and the projective plane on a sphere. The
  sphere and the double torus are compared with a torus cell by cell, everywhere but at their
  curved corners.
- **The hyperbolic plane** against its symmetry group: the number of cells at each number of steps
  from the middle is compared with a count made in exact arithmetic, with nothing in common with
  the code that builds the patch.
- **The closed hyperbolic surfaces** are counted like the others, laid over themselves from other
  cells to check that no cell is special, laid under the hyperbolic patch to check how far out they
  are like the plane, and the small ones are compared with the same surfaces made another way.
- **The pictures** are read off the same list of joined sides that the simulation is built from, and
  the tests check that every shape in space closes up exactly where its sheet is joined.
- **Sizes.** For each surface made by joining a sheet, on each lattice, every size up to 21 x 7 is
  joined and examined, and the sizes accepted are exactly the ones that make the surface, but for
  one: four edge+vertex triangles do close up into a tetrahedron, which is refused along with the
  other sheets one triangle high.

## In recordings and experiments

`autorun` records the surface of each session (`session_metadata.surface`, schema v4). `wrap` keeps
the meaning it always had, 1 for a torus and 0 for a flat plane, and is NULL on the others. A
database made before the surface was a setting takes tori and flat planes only.

`census`, `sweep` and `damage` take `--surface`, a torus unless it is given and whatever the config
says. Their records name the surface only when it is not a torus, so a torus's record is what it
always was, and a record that names none is a torus's. `soup` and `discover` always run on a torus:
`soup` names objects up to translation, which only a torus has in every direction, and `discover`
scores its rules on one. [experiments.md](experiments.md#on-another-surface) has the details.

## In the code

`core.surfaces.join(shape, width, height, surface)` gives the list of joined sides,
`surface_adjacency` the neighbours it makes, and `topology` the count. `LatticeGrid` takes
`surface=`. To add a surface that is one sheet, give `core.surfaces` the motions that take the
sheet's sides to each other (`_generators`) and its sizes. The neighbours, the count, the marks and
the 3D view's seams follow from those. It also needs a name and a line of description
(`ui/seams.py`) and, for the 3D view, a shape in space (`ui/torus/shapes.py`).
