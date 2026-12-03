# -*- coding: utf-8 -*-
"""Q4 drying-event detection and bracket refinement (frozen Q3 procedure).

M(t) = max_i X_i(t);  t_d = inf{t : M(t) < 0.15}.
When a step crosses the threshold, bisect the bracket with local re-solves
until its width <= config.event_refinement_width (0.01 s), replicating the
frozen Q3 history handling inside the refinement.
"""
import numpy as np

from picard import bdf2_step


def critical_analysis(moisture, locations, tolerance):
    """Return (maximum, argmax_location or None, plateau, maximum_set_size).

    locations: physical coordinates used only for reporting the argmax.
    """
    maximum = float(np.max(moisture))
    maximum_set = np.flatnonzero(moisture >= maximum - tolerance)
    plateau = bool(
        len(maximum_set) > 1 and float(np.max(moisture) - np.min(moisture)) <= tolerance
    )
    if plateau:
        return maximum, None, True, int(len(maximum_set))
    return maximum, float(locations[int(maximum_set[0])]), False, int(len(maximum_set))


def refine_event(
    temperature_old,
    moisture_old,
    temperature_previous,
    moisture_previous,
    dt_previous,
    first_step,
    t_start,
    t_end,
    environment,
    xi_grid,
    radius_at,
    parameters,
    config,
    scheme,
    properties=None,
):
    """Bisect [t_start, t_end] until width <= event_refinement_width.

    radius_at: callable R(t) (constant provider in Mode A). Returns
    (td, ta, previous_max, final_temperature, final_moisture).
    """
    ta = float(t_start)
    tb = float(t_end)
    Ta = np.array(temperature_old, copy=True)
    Ca = np.array(moisture_old, copy=True)
    Tpa = np.array(temperature_previous, copy=True)
    Cpa = np.array(moisture_previous, copy=True)
    dpa = float(dt_previous)
    fa = bool(first_step)
    previous_max = float(np.max(Ca))

    while tb - ta > config.event_refinement_width:
        tm = 0.5 * (ta + tb)
        dtm = tm - ta
        Tm, Cm, _, _, _ = bdf2_step(
            Ta,
            Ca,
            Tpa,
            Cpa,
            dtm,
            dpa,
            fa,
            tm,
            environment,
            xi_grid,
            radius_at(tm),
            parameters,
            config,
            scheme,
            properties=properties,
        )
        if float(np.max(Cm)) < parameters.threshold_moisture:
            tb = tm
        else:
            Tpa, Ta = Ta, Tm
            Cpa, Ca = Ca, Cm
            dpa = dtm
            fa = False
            ta = tm
            previous_max = float(np.max(Cm))

    Tf, Cf, _, _, _ = bdf2_step(
        Ta,
        Ca,
        Tpa,
        Cpa,
        tb - ta,
        dpa,
        fa,
        tb,
        environment,
        xi_grid,
        radius_at(tb),
        parameters,
        config,
        scheme,
        properties=properties,
    )
    return tb, ta, previous_max, Tf, Cf
