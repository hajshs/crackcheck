# CrackCheck Flutter App

Screens: **Splash** → **Scan/Action** (Take Photo / Upload Photo) → **Results**
(prediction, confidence breakdown, measurements, recommendation, re-analyze),
matching the Figma reference design (dark theme, cracked white/orange wordmark,
rounded card rows).

## 1. Turn this into a runnable Flutter project

This folder contains the `lib/` source and `pubspec.yaml`, but not the
generated native `android/` / `ios/` platform folders (those are created by the
Flutter CLI, not something to hand-author). Set it up like this:

```bash
flutter create --org com.yourteam crackcheck_app
```

Then **copy this repo's `lib/` folder and `pubspec.yaml` into the new project**,
overwriting the generated defaults:

```bash
cp -r lib/* crackcheck_app/lib/
cp pubspec.yaml crackcheck_app/pubspec.yaml
cd crackcheck_app
flutter pub get
```

## 2. Add camera/gallery permissions

**Android** — in `android/app/src/main/AndroidManifest.xml`, add inside `<manifest>`:
```xml
<uses-permission android:name="android.permission.CAMERA" />
<uses-permission android:name="android.permission.READ_MEDIA_IMAGES" />
```

**iOS** — in `ios/Runner/Info.plist`, add inside the root `<dict>`:
```xml
<key>NSCameraUsageDescription</key>
<string>CrackCheck needs camera access to photograph wall cracks.</string>
<key>NSPhotoLibraryUsageDescription</key>
<string>CrackCheck needs photo library access to analyze existing photos.</string>
```

## 3. Point the app at your backend

Open `lib/services/api_service.dart` and set `baseUrl`:

| Situation | baseUrl |
|---|---|
| Android emulator, backend on your laptop | `http://10.0.2.2:8000` (already the default) |
| iOS simulator, backend on your laptop | `http://localhost:8000` |
| Real phone, same Wi-Fi as your laptop | `http://<your-laptop-LAN-IP>:8000` |
| Live demo via ngrok | `https://xxxx.ngrok-free.app` |
| Deployed backend | `https://your-backend-domain.com` |

## 4. Run it

```bash
flutter run
```

## What's implemented

- **Splash screen** — wordmark + tagline, auto-advances after ~1.4s
- **Scan/Action screen** — "Take Photo" opens the camera; "Upload Photo" opens
  the gallery (via `image_picker`); both immediately upload the image to
  `POST /analyze` on the backend and show a loading state
- **Results screen** — displays the OpenCV-annotated crack image (or Grad-CAM
  overlay if no crack was found, i.e. Normal prediction), the prediction label,
  a confidence readout with a per-class probability breakdown, pixel
  measurements (length/width/area) when applicable, the recommendation text,
  and a "Re-analyze" button that returns to the scan screen
- **Error handling** — network failures, unreachable backend, and non-200
  responses all surface as a snackbar rather than crashing

## What's a reasonable next step (not yet built)

- Local history of past scans (would need on-device storage, e.g. `sqflite` or
  `shared_preferences` -- happy to add if you want it)
- Auth / user accounts (not part of the reference design, so left out)
- Pinch-to-zoom on the result image
