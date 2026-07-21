# RealTrajectorySend camera-driven send design

## Goal

Count only distinct passthrough camera frames and keep every transmitted image paired with controller poses aligned to that image's camera timestamp. Preserve the configurable ZMQ publish rate (for example 15 or 30 Hz) without retransmitting the same camera bundle.

## Frame identity

`PassthroughCameraAccess.IsUpdatedThisFrame` remains a readiness hint, but it is not frame identity. A camera frame is new only when its valid monotonic camera timestamp differs from the last accepted timestamp. Repeated observations of the same timestamp do not increment image Hz and do not rebuild the image payload.

## Data flow

On each Unity `Update`:

1. Check camera readiness and `IsUpdatedThisFrame`.
2. Read the camera timestamp before doing the image copy.
3. Ignore the observation when the timestamp is invalid or equal to the last accepted timestamp.
4. For a new timestamp, copy the 320x240 image and resolve left/right TCP poses against that same timestamp using the existing pose-history lookup.
5. Store the resulting image, poses, and capture time as one pending bundle and increment the fresh-image counter once.
6. At the configured publish tick, send the latest pending bundle only if it has not already been sent. Assign its ZMQ sequence number at successful send attempt time.

If multiple camera frames arrive between publish ticks, the newest complete bundle replaces the older unsent bundle. This bounds latency and memory. If no new complete bundle exists, the publish tick sends nothing.

## Rates and status

- `image Hz`: distinct valid camera timestamps accepted into complete bundles.
- `ee Hz`: complete timestamp-aligned image/EE bundles built.
- `payload Hz`: bundles successfully accepted by the nonblocking ZMQ publisher.
- `target`: configured maximum publish tick rate, not a guarantee that missing camera frames will be duplicated.

At a target below camera rate, old unsent bundles may be replaced. At a target equal to or above camera rate, payload rate remains limited by distinct complete camera bundles.

## Failure behavior

- Invalid/repeated camera timestamp: ignore without sending.
- Missing timestamp-aligned pose: do not create a bundle; retain the previous pending bundle state without retransmitting it.
- ZMQ send failure: retain the pending unsent bundle for a later publish tick and expose the existing error status.

## Verification

- A repeated camera timestamp increments none of the three rate counters and cannot produce a second payload.
- A changed timestamp creates at most one complete bundle.
- A 15 Hz target receiving faster camera frames sends at most 15 unique bundles per second.
- Image and EE metadata in every payload use the same camera timestamp.
- The Unity project compiles after the change.
