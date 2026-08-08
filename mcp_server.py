import os
import spotipy
import truststore
from dotenv import load_dotenv
from fastmcp import FastMCP
from spotipy.oauth2 import SpotifyOAuth

load_dotenv()
truststore.inject_into_ssl()

SCOPES = [
    "user-library-read",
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
    This server interacts with a user's personal Spotify account and
    Spotify's public catalog data.
 
    Available Capabilities:
    - Search Spotify tracks by song name, artist, or keywords.
    - Retrieve the user's most-listened-to tracks over different time ranges.
    - Look up an artist's genres, popularity, follower count, and image.
    - Search for an album and retrieve its full tracklist.
    """
)


@mcp.tool()
def search_track(query: str, limit: int = 5) -> list[dict]:
    """Search Spotify's public catalog for tracks matching a song name, artist, album, or general keywords."""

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
def get_top_tracks(time_range: str = "medium_term", limit: int = 10) -> list[dict]:
    """Get the current user's most-listened-to tracks from their personal Spotify listening history."""
    
    sp = get_spotify_client()

    results = sp.current_user_top_tracks(limit=limit, time_range=time_range)
    tracks = results["items"]

    top_tracks = [{
        "name": t["name"],
        "artist": " ".join(a["name"] for a in t["artists"]),
        "album": t["album"]["name"],
        "album_art": t["album"]["images"][0]["url"] if t["album"]["images"] else None,
        "duration_ms": t["duration_ms"],
        "uri": t["uri"]
        } for t in tracks
    ]

    return top_tracks



# --------------------------
# ----- ARTIST LOOKUPS -----
# --------------------------

def _find_artist(sp: spotipy.Spotify, artist_name: str) -> dict | None:
    """Internal helper: resolve an artist name to a Spotify artist object."""
    results = sp.search(q=artist_name, type="artist", limit=1)
    items = results["artists"]["items"]
    return items[0] if items else None


@mcp.tool()
def get_artist_info(artist_name: str) -> dict:
    """Look up an artist"""
    sp = get_spotify_client()
    artist = _find_artist(sp, artist_name)
 
    if not artist:
        return {"error": f"No artist found matching '{artist_name}'"}
 
    return {
        "name": artist["name"],
        "uri": artist["uri"],
        "image": artist["images"][0]["url"] if artist["images"] else None
    }



# -------------------------
# ----- ALBUM LOOKUPS -----
# -------------------------
 
@mcp.tool()
def get_album_tracks(album_name: str, artist_name: str = "") -> list[dict]:
    """Search for an album and return its full tracklist."""
    sp = get_spotify_client()
    query = f"album:{album_name}"
    if artist_name:
        query += f" artist:{artist_name}"
 
    results = sp.search(q=query, type="album", limit=1)
    items = results["albums"]["items"]
 
    if not items:
        return [{"error": f"No album found matching '{album_name}'"}]
 
    album = items[0]
    tracks = sp.album_tracks(album["id"])["items"]
 
    return [{
        "track_number": t["track_number"],
        "name": t["name"],
        "artist": " ".join(a["name"] for a in t["artists"]),
        "duration_ms": t["duration_ms"],
        "explicit": t["explicit"],
        "uri": t["uri"]
    } for t in tracks]

if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="127.0.0.1", port=8000)