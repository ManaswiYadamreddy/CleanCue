# Example inputs

Ten faces from the FFHQ validation split used in the project, damaged with the project's synthetic degradation
levels (`hqprompt/degrade.py`, `work/sweep/lq/sev{k}`; each: Gaussian blur, downscale, noise, JPEG, back to 512 px).
File names are `ffhq_<id>_l<level>.jpg`, plus 160 px thumbnails.

| Level | blur sigma | downscale | noise sigma | JPEG quality | faces |
|---|---|---|---|---|---|
| 1 | 1 | 2x | 3 | 90 | 22287, 38062 |
| 2 | 2 | 4x | 8 | 70 | 11844, 63499 |
| 3 | 4 | 8x | 12 | 50 | 44775, 15492, 24106 |
| 4 | 6 | 12x | 18 | 40 | 47502, 28373, 33992 |

FFHQ: Karras et al., "A Style-Based Generator Architecture for GANs" (NVIDIA). Dataset under CC BY-NC-SA 4.0; the
individual images are under their own Flickr licenses (CC BY, CC BY-NC, Public Domain Mark, CC0, US Gov). Non-commercial
use only.
