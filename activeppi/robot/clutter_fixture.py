"""Fixture generation only. Never import placements in planning, perception or scoring."""

def arrange():
    # Positions are reset commands for the fixture, in base metres.
    return [dict(name=name, asset=asset, position=[x, y, -.130], body_mode='dynamic')
            for name, asset, x, y in [('cup','cup',-.32,.448), ('cup_b','cup',.045,.447),
                                      ('cup_c','cup',.41,.515), ('rack','rack',-.42,.67)]]
