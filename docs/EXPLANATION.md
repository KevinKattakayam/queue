# How strict queue service works

The strict replay keeps the known attendant, track 1, out of the customer visits. When the attendant is occluded, the overlay can show the last known box. Visit identities are linked across tracker changes using position, appearance, and clip-specific track links.

The bottom-center point of each box determines queue and service membership. When the counter is free, replay can select one eligible customer in the service region. Only that customer's samples contribute to service dwell. Waiting customers keep their queue labels. Service confirmation makes the visit terminal and usually releases the active slot.

Replay smooths foot positions, estimates speed over the preceding half second, and checks distance from the service front. The preset allows brief tracking or boundary flicker and requires two seconds of qualifying samples. The output records when the customer first qualified at the counter, when the confirming dwell began, and when service was confirmed. The returning-visit exception and limits of the service polygon are documented with the results. [Timing and calibration limits](RESULTS.md#timing-and-calibration-limits)

A queued visit that leaves starts a grace period. A timely return cancels the pending abandonment for that same visit. The event becomes `ABANDONED` when the grace period expires without a qualifying return. The per-frame counter file and event CSV allow the video overlay to be checked against these outcomes.
