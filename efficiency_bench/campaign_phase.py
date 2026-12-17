"""Enforce snapshot deadlines within the approved runtime."""

from decimal import Decimal, InvalidOperation, ROUND_FLOOR


def _number(value, name, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(name + ' must be a finite number')
    try:
        result = Decimal(str(value))
    except InvalidOperation:
        raise ValueError(name + ' must be a finite number') from None
    if not result.is_finite() or result < 0 or positive and result == 0:
        raise ValueError(name + ' must be ' + ('positive' if positive else 'nonnegative'))
    return result


def _floor(value):
    return int(value.to_integral_value(rounding=ROUND_FLOOR))


def funded_cutoff(runtime_admission):
    """Freeze a funded absolute cutoff from ``admit_runtime``'s returned plan.

    Persist this whole returned object before queueing/uploading a phase. Its
    ``compute_cutoff_epoch`` is floored, never rounded beyond funded compute.
    Revalidating a persisted plan rejects any later stored cutoff. Archival time
    stays between the compute cutoff and the absolute segment stop deadline.
    """
    if not isinstance(runtime_admission, dict):
        raise ValueError('Funded runtime must be an admission object')
    plan = dict(runtime_admission)
    if plan.get('funding_admitted', plan.get('admitted')) is not True:
        raise ValueError('Unadmitted infrastructure cannot fund a phase')
    boot = _number(plan.get('current_boot_started_at'), 'current_boot_started_at')
    maximum = _number(plan.get('segment_maximum_seconds'), 'segment_maximum_seconds', True)
    margin = _number(plan.get('archive_margin_seconds'), 'archive_margin_seconds', True)
    runtime = _number(plan.get('funded_runtime_seconds', plan.get('runtime_seconds')),
                      'funded_runtime_seconds', True)
    elapsed = _number(plan.get('current_boot_elapsed_seconds'), 'current_boot_elapsed_seconds')
    # Float serialization can introduce sub-microsecond differences. It cannot
    # justify a whole additional second or a later persisted cutoff.
    if maximum <= margin or abs(maximum - (elapsed + runtime + margin)) > Decimal('0.00001'):
        raise ValueError('Funded segment maximum differs from admitted boot/runtime/archive time')
    cutoff = _floor(boot + maximum - margin)
    stop = _floor(boot + maximum)
    if 'compute_cutoff_epoch' in plan:
        stored = _number(plan['compute_cutoff_epoch'], 'compute_cutoff_epoch')
        if stored > cutoff:
            raise ValueError('Persisted compute cutoff exceeds the funded absolute deadline')
        cutoff = min(cutoff, _floor(stored))
    if 'segment_stop_deadline_epoch' in plan and plan['segment_stop_deadline_epoch'] != stop:
        raise ValueError('Persisted stop deadline differs from the funded segment')
    return {**plan, 'funding_admitted': True, 'funded_runtime_seconds': float(runtime),
            'compute_cutoff_epoch': cutoff, 'segment_stop_deadline_epoch': stop,
            'deadline_origin': 'funded VM boot plus total segment maximum minus archive margin',
            'archive_margin_reserved': True, 'queue_delay_extends_deadline': False}
