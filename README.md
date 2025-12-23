# lofi-music-generator

Video of the build process: https://www.youtube.com/watch?v=pFTAEqYqRc4

A real-time music generation app using NiceGUI and Google Lyria API. Generate custom lofi music tracks for your video scripts.

## Features

- Parse video scripts and automatically generate music plans
- Real-time music generation using Google Lyria API
- Dynamic prompt generation based on script content
- Beautiful Spotify-inspired dark UI
- Export generated music as MP3

## Setup

1. Clone this repository:
```bash
git clone git@github.com:GaurabAryal/lofi-music-generator.git
cd lofi-music-generator
```

2. Create a virtual environment and install dependencies:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

3. Set up your Google API key:
```bash
export GOOGLE_API_KEY=your_api_key_here
```

Or create a `.env` file:
```
GOOGLE_API_KEY=your_api_key_here
```

4. Run the application:
```bash
python main.py
```

The app will be available at `http://localhost:8080`

## Usage

1. Enter your video script in the textarea. The script will be parsed to determine:
   - Section vibes (Talking Head, Montage/Intro, Transition)
   - Duration for each section
   - Music parameters (density, mute_drums)

2. Click "Generate Music" to create your custom track

3. Download the generated MP3 file

## Requirements

- Python 3.11+
- Google API key with access to Gemini and Lyria APIs
- See `requirements.txt` for Python dependencies

## License

MIT
