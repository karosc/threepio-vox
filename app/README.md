# Threepio Vox

An English Wyoming TTS app for x86-64 Home Assistant OS. Generate speech locally with VoXtream3 and one authorized speaker recording. Choose dry audio or the Double robotic effect. Optionally load a speaker adapter trained on another computer.

Read the **Documentation** tab before starting. Supply a short WAV or explicitly select the published prompt. First startup downloads about 1.1 GB of verified assets. No GPU is required. [VoXtream3 weights](https://huggingface.co/herimor/voxtream3) are CC BY-NC 4.0.

For the original **Threepio 3.0** preset, enable **Use the published sample** if permitted, choose **Double**, and leave **Load adapter.safetensors** off. Try **Speech gain (dB)** at 3 if the voice is quieter than Piper. No training clips are needed. After the first successful startup you can disable model downloads.
