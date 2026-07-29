from umi_verifier.types import EpisodeVerdict, TierResult

def aggregate(episode_id: str, tiers: list) -> EpisodeVerdict:
    codes = []
    for t in tiers:
        for c in t.fail_codes:
            if c not in codes:
                codes.append(c)
    return EpisodeVerdict(episode_id=episode_id,
                          passed=all(t.passed for t in tiers),
                          fail_codes=codes, tiers=list(tiers))
