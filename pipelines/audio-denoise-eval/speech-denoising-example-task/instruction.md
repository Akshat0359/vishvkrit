# Recover a clean voice from a noisy recording

A recording of a single speaker is at `/app/data/noisy_speech.wav`. It is approximately 18 seconds long and was captured in a crowded environment. Background babble and ambient noise obscure the speaker throughout.

Your task is to produce a clean version of the speech with background noise removed. Use only the tools and libraries available in the environment. Do not download models or data.

Probe the audio to understand its sample rate and duration. Analyse the noise profile and get rid of it using available tools. Write the denoised audio to `/app/output/denoised.wav` at the same sample rate as the input and in WAV format.

The output must match the input duration and remain in WAV format. Do not silence the entire file.
