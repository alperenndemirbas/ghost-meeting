# Privacy Policy — Ghost Meeting

Ghost Meeting is a personal, non-commercial project that detects unused ("ghost") meeting room bookings.

## What the app accesses

- **Google Calendar (events only):** the app reads and manages events on one meeting-room calendar so it can tell whether a booked meeting has started, and release or create bookings on request.
- **Camera and microphone of the room:** images and audio are processed locally on the owner's own machine and are never uploaded to any external service. Video is not stored. When the room asks someone whether to book it, their spoken answer is recorded on the local disk (the audio and its transcript) to improve the system. The speech recognition and the language model both run locally. These recordings can be deleted at any time.
- **Slack:** the app sends direct messages to meeting organizers, receives their button replies and answers the `/kayit` and `/verilerimi-sil` commands.

## Face data

Face registration is optional and starts only after explicit consent, given with a button in Slack (`/kayit`). The person then records their face with their own phone or computer on a page served by the owner's machine over the local network. The pictures go straight to that machine, not through Slack, are processed in memory and are not stored. What is stored, only on that machine, is the person's name, e-mail address, Slack ID, time of consent and a numeric face vector. All of it can be deleted at any time with the `/verilerimi-sil` Slack command.

## Sharing

No personal data is sold, shared with third parties, or used for advertising. Google user data is used only to provide the features described above.

## Contact

Alperen Demirbaş — aperendemirbas@gmail.com
