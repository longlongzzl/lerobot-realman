"""Scale PhysX link masses and inertias to the sliced, empty PLA cabinet."""
import json
from pathlib import Path


LINK_KG = json.loads((Path(__file__).parent/'print_mass_kg.json').read_text())
LINK_KG['removable_ballast'] = json.loads((Path(__file__).parent/'dimensions.json').read_text())['simulation_ballast_kg']
TOTAL_KG = sum(LINK_KG.values())


def set_link_masses(art):
    seen = set()
    for link in art.links:
        name, = [key for key in LINK_KG if link.name.endswith(key)]
        assert name not in seen
        seen.add(name)
        mass = LINK_KG[name]
        inertia = link.inertia * (mass / link.mass)
        link.set_mass(mass)
        link.set_inertia(inertia)
    assert seen == set(LINK_KG)
