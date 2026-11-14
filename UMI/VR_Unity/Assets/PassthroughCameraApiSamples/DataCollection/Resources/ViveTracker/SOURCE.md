# VIVE Tracker (3.0) visual model

Source: HTC's [official developer page](https://developer.vive.com/eu/hardware/tracker3/)
and [3D model archive](https://dl.vive.com/Tracker/3D_model/VIVE_Tracker_3.0_3D.zip).
Archive SHA256: `29be0d816173029a55c18afaf54feef164840933fd950ebe2f428088fd7e835e`.

The OBJ and diffuse PNG are unchanged vendor files. Unity imports the OBJ at scale 1;
the numeric dimensions are approximately 0.079 x 0.071 x 0.044 metres despite the
OBJ header's centimetre comment. Material uses the supplied diffuse texture.
No explicit redistribution licence was found in the archive. Review the vendor's
terms before publishing these assets; adding them locally is not a licence grant.

The imported mesh child has a local Y-axis 180-degree rotation: Unity's OBJ
import applies an X reflection, while the SteamVR-to-Unity pose conversion uses
a Z reflection. This mesh-only correction reconciles those bases without changing
the tracker pose, RGB axes, calibration, scale, or position. Physical tracking-origin
alignment has not been measured; this is not a mounting-offset calibration.
