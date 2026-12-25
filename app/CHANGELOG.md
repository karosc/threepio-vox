# Changelog

## 0.3.0

- Add **Speaking speed** to the app configuration and `--speed` to `say` and `serve`.
- Set `speed: 0.90` for slower speech. The default of 1.00 keeps the existing output unchanged.
- Apply the pitch-preserving tempo filter before Double and speech gain. Save and restart after changing speed.

## 0.2.0

- Add speech gain from -18 to +12 dB with soft peak limiting and a neutral default.

## 0.1.0

- Add English CPU speech with a local reference, optional speaker adapter and Double effect.
- Serve full and incremental Wyoming requests and announce the endpoint to Supervisor.
- Verify pinned model files and support cached offline operation.
