import os
import spotipy
import truststore
from dotenv import load_dotenv
from fastmcp import FastMCP
from spotipy.oauth2 import SpotifyOAuth

load_dotenv()
truststore.inject_into_ssl()

SCOPES = [
    "user-read-currently-playing",
    "user-read-playback-state",
    "user-modify-playback-state",
    "playlist-modify-public",
    "playlist-modify-private",
    "user-library-read",
    "user-library-modify",
    "user-top-read"
]

spotify_client = None


def get_spotify_client():
    global spotify_client

    if spotify_client is None:
        auth_manager = SpotifyOAuth(
            client_id=os.getenv("SPOTIFY_CLIENT_ID"),
            client_secret=os.getenv("SPOTIFY_CLIENT_SECRET"),
            redirect_uri=os.getenv("SPOTIFY_REDIRECT_URI"),
            scope=SCOPES,
            open_browser=True
        )

        spotify_client = spotipy.Spotify(auth_manager=auth_manager)

    return spotify_client

mcp = FastMCP(
    "Spotify MCP",
    instructions = """
    This server interacts with a user's personal Spotify account

    Available Capabilities:
    - Search Spotify tracks by song name, artist, or keywords.
    - Save tracks to the user's Spotify Liked Songs library.
    - Retrieve the user's most-listened-to tracks over different time ranges.
    """
)

@mcp.tool()
def search_track(query: str, limit: int = 5) -> list[dict]:

    sp = get_spotify_client()
    results = sp.search(q=query, type="track", limit=limit)
    tracks = results["tracks"]["items"]

    track_results = [{
        "name": t["name"],
        "artist": " ".join(a["name"] for a in t["artists"]),
        "album": t["album"]["name"],
        "type": t["type"],
        "uri": t["uri"],
        "album_art": t["album"]["images"][0]["url"] if t["album"]["images"] else None,
        "duration_ms": t["duration_ms"],
        "explicit": t["explicit"]
        } for t in tracks
    ]

    return track_results

@mcp.tool()
def add_to_library(track_uri: str) -> dict:

    sp = get_spotify_client()
    track_id = track_uri.split(":")[-1]
    sp.current_user_saved_tracks_add([track_uri])

    saved_confirmation = {"status": "saved", "uri": track_uri}

    return saved_confirmation

@mcp.tool()
def get_top_tracks(time_range: str = "medium_term", limit: int = 10) -> list[dict]:

    sp = get_spotify_client()

    results = sp.current_user_top_tracks(limit=limit, time_range=time_range)
    tracks = results["items"]

    top_tracks = [{
        "name": t["name"],
        "artist": " ".join(a["name"] for a in t["artists"]),
        "album": t["album"]["name"],
        "album_art": t["album"]["images"][0]["url"] if t["album"]["images"] else None
        } for t in tracks
    ]

    return top_tracks

if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="127.0.0.1", port=8000)