"""MuJoCo 3.3.7 planar-pushing model and controlled support interventions.

All dimensions are metres, times seconds, and forces newtons. The legacy box
model retains the archived scene defaults. The rod's 100 kg surrogate is a
numerical prescription, not the physical pusher mass.
"""
from functools import lru_cache

import mujoco

VARIANTS = ("box", "box_noslip", "grid", "grid_noslip")
BLOCK_MASS = 0.8374
SIDE = 0.09
HEIGHT = 0.013
HALF_HEIGHT = HEIGHT / 2
GRAVITY = 9.81
RADIUS = 0.001  # numerical sphere support radius, not part of the apparatus
BASE_DT = 0.001


def model_xml(variant="box", floor_mu=0.25, tip_mu=0.25, *, grid_n=7,
              dt=BASE_DT, cone="elliptic", impratio=1.0, noslip_iterations=None,
              support_solref=0.006):
    """Build the scene. The square is always free and the rod has two slides.

    With grid support each contact lies at the midpoint of a square cell. All
    pads touch the same nominal level, carry zero mass, and interact only with
    the floor. The original box still supplies mass, inertia and side contact.
    """
    if variant not in VARIANTS or cone not in {"elliptic", "pyramidal"}:
        raise ValueError(f"Unknown variant or cone: {variant}, {cone}")
    if grid_n < 1 or min(floor_mu, tip_mu) < 0 or min(impratio, dt) <= 0:
        raise ValueError("Invalid contact parameter")
    grid = variant.startswith("grid")
    noslip = 5 if variant.endswith("noslip") else 0
    if noslip_iterations is not None:
        noslip = noslip_iterations
    pads, support_geoms = [], ["block"]
    mask = 'contype="0" conaffinity="0"' if grid else ''
    if grid:
        support_geoms = []
        for i in range(grid_n):
            for j in range(grid_n):
                x = SIDE * ((i + 0.5) / grid_n - 0.5)
                y = SIDE * ((j + 0.5) / grid_n - 0.5)
                name = f"pad_{i}_{j}"
                pads.append(f'<geom name="{name}" type="sphere" size="{RADIUS}" '
                            f'pos="{x:.12g} {y:.12g} {RADIUS-HALF_HEIGHT:.12g}" '
                            f'mass="0" {mask}/>')
                support_geoms.append(name)
    def pair(a, b, mu, tau=0.006):
        return (f'<pair geom1="{a}" geom2="{b}" condim="3" '
                f'friction="{mu:.12g} {mu:.12g} .005 .0001 .0001" solref="{tau:.12g} 1"/>')
    support = [pair("wood", name, floor_mu, support_solref) for name in support_geoms]
    return f"""<mujoco>
      <option timestep="{dt:.12g}" gravity="0 0 -9.81" cone="{cone}"
              integrator="implicitfast" iterations="80" impratio="{impratio:.12g}"
              noslip_iterations="{noslip}"/>
      <worldbody>
        <geom name="wood" type="plane" size="2 2 .1" {mask}/>
        <body name="square" pos="0 0 .0065">
          <freejoint/>
          <geom name="block" type="box" size=".045 .045 .0065" mass=".8374" {mask}/>
          {" ".join(pads)}
        </body>
        <body name="rod" pos="0 0 .012">
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <geom name="tip" type="cylinder" size=".00475 .009" mass="100" {mask}/>
        </body>
      </worldbody>
      <contact>{" ".join(support)}{pair("block", "tip", tip_mu)}</contact>
    </mujoco>"""


@lru_cache(maxsize=256)
def build_model(variant="box", floor_mu=0.25, tip_mu=0.25, **options):
    """Return a shared compiled model. Callers create/reset their own MjData.

    Changes to model fields would mutate the cache. Use model_xml followed by
    MjModel.from_xml_string for experiments that need to mutate model fields.
    """
    return mujoco.MjModel.from_xml_string(model_xml(variant, floor_mu, tip_mu, **options))
