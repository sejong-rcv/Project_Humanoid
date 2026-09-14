"""Display reference enrollment separately from tracking loss."""


def tracking_summary(frame,references,banks):
    result={}
    for ref in references:
        zone=ref['zone']
        bank=next((b for b in banks if b['zone']==zone and b['reference_id']==ref['frame']),None)
        enrolled=frame>=ref['frame']
        if not enrolled:bank=None
        result[zone]=dict(reference_seconds=ref['frame']/30,seed_count=len(ref['seed_xy']),
                          status='NOT_ENROLLED' if not enrolled else ('TRACKING' if bank else 'TRACK_UNAVAILABLE'),
                          tracked=len(bank['xy']) if bank else 0,visible=sum(bank['usable']) if bank else 0,
                          inliers=len(bank['inlier_ids']) if bank else 0)
    return result
