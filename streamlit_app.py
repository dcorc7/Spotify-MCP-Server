import asyncio
import json
import os

import streamlit as st
import truststore
from dotenv import load_dotenv
from fastmcp import Client
from google import genai
from google.genai import types

import atexit
import subprocess
import sys
import socket

truststore.inject_into_ssl()

load_dotenv()

MCP_URL = "http://127.0.0.1:8000/mcp"
MODEL = "gemini-3.1-flash-lite"

gemini_client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

def run_async(coro):
    return asyncio.run(coro)

def extract(result):
    if hasattr(result, "data") and result.data is not None:
        return result.data
    if hasattr(result, "content") and result.content:
        try:
            return json.loads(result.content[0].text)
        except (json.JSONDecodeError, ValueError):
            return result.content[0].text

async def _call_tool(tool_name, **kwargs):
    async with Client(MCP_URL) as client:
        return await client.call_tool(tool_name, kwargs)

async def _list_tools():
    async with Client(MCP_URL) as client:
        return await client.list_tools()

def call_tool(tool_name, **kwargs):
    return extract(run_async(_call_tool(tool_name, **kwargs)))

def clean_schema(schema):
    if isinstance(schema, dict):
        cleaned = {}

        for k, v in schema.items():
            if k == "additionalProperties":
                continue

            cleaned[k] = clean_schema(v)

        return cleaned

    if isinstance(schema, list):
        return [clean_schema(v) for v in schema]

    return schema

async def _get_gemini_tools(client):
    tools = await client.list_tools()

    functions = []

    for t in tools:
        schema = clean_schema(t.inputSchema)

        functions.append(
            types.FunctionDeclaration(
                name=t.name,
                description=t.description or "",
                parameters=schema
            )
        )

    return functions

SYSTEM_PROMPT = """
You are a Spotify assistant for a live MCP demonstration
 
You can use tools to:
- Search Spotify tracks by song name, artist, or keywords.
- Retrieve the user's most-listened-to tracks over different time ranges.
 
Tool usage rules:
- Never invent Spotofy track URIs, IDs, artist, or song information.
- Always use serach_track before add_to_library. Only save tracks using URIs 
  returned by search_track.
- If a user asks to save a song but the request is ambiguous, search first 
  and choose the most likely match rather than asking unnecessary questions.
- get_top_tracks reflects theuser's personal listening history. It is not a 
  Spotify recommendation or global chart tool.
- Do not claim to perform actions that are unavailable, such as playing music,
  controlling playback, managing playlist, or browsing Spotify charts.
 
Response style:
- Keep responses conversational and concise.
- If a tool call fails, explain the likely issue in simple terms.
- Do not expose raw tool outputs or API errors unless necessary.
"""


async def run_agent(user_query: str, max_turns: int = 5):
    async with Client(MCP_URL) as mcp_client:
        tools = await _get_gemini_tools(mcp_client)

        messages = [{
            "role": "user", 
            "parts": [{"text": user_query}]
        }]

        trace = []

        for _ in range(max_turns):
            response = gemini_client.models.generate_content(
                model=MODEL,
                contents=messages,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    tools=[types.Tool(function_declarations=tools)]
                )
            )

            messages.append(
                {
                    "role": "model",
                    "parts": response.candidates[0].content.parts
                }
            )

            tool_calls = response.function_calls or []

            if not tool_calls:
                final_text = response.text or ""

                return final_text, trace

            tool_result_blocks = []

            for tool_call in tool_calls:
                result = await mcp_client.call_tool(
                    tool_call.name,
                    dict(tool_call.args)
                )

                output = extract(result)

                trace.append(
                    {
                        "tool": tool_call.name,
                        "input": dict(tool_call.args),
                        "output": output
                    }
                )

                tool_result_blocks.append(
                    types.Part.from_function_response(
                        name=tool_call.name,
                        response={"result": output}
                    )
                )

            messages.append(
                {
                    "role": "user",
                    "parts": tool_result_blocks
                }
            )

def render_search_results(results):
    st.subheader("Search Results")

    header_cols = st.columns([1, 4, 1], vertical_alignment="bottom")

    with header_cols[0]:
        st.write("**Album**")

    with header_cols[1]:
        st.write("**Track**")

    with header_cols[2]:
        st.write("**Duration**")

    st.divider()

    for track in results:
        cols = st.columns([1, 4, 1], vertical_alignment="center")

        with cols[0]:
            if track.get("album_art"):
                st.image(
                    track["album_art"],
                    width=80
                )

        with cols[1]:
            st.markdown(f"**{track['name']}**")
            st.caption(track["artist"])
            st.caption(track["uri"])

        with cols[2]:
            duration = track.get("duration_ms", 0)
            minutes = duration // 60000
            seconds = (duration % 60000) // 1000

            st.write(f"{minutes}:{seconds:02d}")

def render_top_tracks(results):
    st.subheader("Your Top Tracks:")

    header_cols = st.columns([1, 1, 4, 1], vertical_alignment="bottom")

    with header_cols[0]:
        st.write("**#**")

    with header_cols[1]:
        st.write("**Album**")

    with header_cols[2]:
        st.write("**Track**")

    with header_cols[3]:
        st.write("**Duration**")

    st.divider()

    for idx, track in enumerate(results):
        cols = st.columns([1, 1, 4, 1], vertical_alignment="center")

        with cols[0]:
            st.write(f"**{idx + 1}**")

        with cols[1]:
            if track.get("album_art"):
                st.image(
                    track["album_art"],
                    width=80
                )

        with cols[2]:
            st.markdown(f"**{track['name']}**")
            st.caption(track["artist"])
            st.caption(track["uri"])

        with cols[3]:
            duration = track.get("duration_ms", 0)
            minutes = duration // 60000
            seconds = (duration % 60000) // 1000

            st.write(f"{minutes}:{seconds:02d}")
 
 
def render_artist_info(result):
    st.subheader("Artist Info")
 
    if result.get("error"):
        st.warning(result["error"])
        return
 
    cols = st.columns([1, 3], vertical_alignment="center")
 
    with cols[0]:
        if result.get("image"):
            st.image(
                result["image"],
                width=140
            )
 
    with cols[1]:
        st.markdown(f"**{result['name']}**")
        st.caption(result["uri"])
 
 
def render_album_tracks(results):
    st.subheader("Album Tracklist")
 
    if results and isinstance(results[0], dict) and results[0].get("error"):
        st.warning(results[0]["error"])
        return
 
    header_cols = st.columns([1, 4, 1, 1], vertical_alignment="bottom")
 
    with header_cols[0]:
        st.write("**#**")
 
    with header_cols[1]:
        st.write("**Track**")
 
    with header_cols[2]:
        st.write("**Duration**")
 
    with header_cols[3]:
        st.write("**Explicit**")
 
    st.divider()
 
    for track in results:
        cols = st.columns([1, 4, 1, 1], vertical_alignment="center")
 
        with cols[0]:
            st.write(track["track_number"])
 
        with cols[1]:
            st.markdown(f"**{track['name']}**")
            st.caption(track["artist"])
            st.caption(track["uri"])
 
        with cols[2]:
            duration = track.get("duration_ms", 0)
            minutes = duration // 60000
            seconds = (duration % 60000) // 1000
 
            st.write(f"{minutes}:{seconds:02d}")
 
        with cols[3]:
            st.write("🅴" if track.get("explicit") else "—")
 
 
def render_agent_response(final_text, trace):
    st.markdown(final_text)
 
    for step in trace:
        tool = step["tool"]
        output = step["output"]
 
        if tool == "search_track":
            render_search_results(output)
 
        elif tool == "get_top_tracks":
            render_top_tracks(output)

 
        elif tool == "get_artist_info":
            render_artist_info(output)
 
        elif tool == "get_album_tracks":
            render_album_tracks(output)
 
        else:
            with st.expander(f"{tool} result"):
                st.json(output)

def render_manual_tool_result(tool_name, output):
    """Reuse the same renderers as the agentic tab when the tool is recognized,
    otherwise fall back to raw JSON."""
    st.markdown("**Result:**")
 
    if tool_name == "search_track":
        render_search_results(output)
    elif tool_name == "get_top_tracks":
        render_top_tracks(output)
    elif tool_name == "get_artist_info":
        render_artist_info(output)
    elif tool_name == "get_album_tracks":
        render_album_tracks(output)
    else:
        st.json(output)
 
 
def render_manual_tool_input(field_name, field_schema, required, key_prefix):
    """Render a single Streamlit input widget for one property in a tool's
    input schema, based on its declared JSON schema type."""
    field_type = field_schema.get("type", "string")
    is_required = field_name in required
    label = f"{field_name} *" if is_required else field_name
    help_text = field_schema.get("description")
    widget_key = f"{key_prefix}_{field_name}"
 
    enum_values = field_schema.get("enum")
    if enum_values:
        options = ["— none —"] + list(enum_values) if not is_required else list(enum_values)
        choice = st.selectbox(label, options, help=help_text, key=widget_key)
        return None if choice == "— none —" else choice
 
    if field_type == "integer":
        return st.number_input(label, value=0, step=1, format="%d", help=help_text, key=widget_key)
 
    if field_type == "number":
        return st.number_input(label, value=0.0, help=help_text, key=widget_key)
 
    if field_type == "boolean":
        return st.checkbox(label, help=help_text, key=widget_key)
 
    if field_type == "array":
        raw = st.text_input(f"{label} (comma-separated)", help=help_text, key=widget_key)
        return [v.strip() for v in raw.split(",") if v.strip()]
 
    # default: string / anything else
    return st.text_input(label, help=help_text, key=widget_key)
 
 
def render_manual_tools_tab():
    st.subheader("Manual Tool Testing")
    st.caption("Call individual MCP tools directly, without the LLM")
 
    if not is_mcp_running():
        st.info("Start the MCP server to browse and call tools.")
        return
 
    if "mcp_tools" not in st.session_state:
        try:
            st.session_state.mcp_tools = run_async(_list_tools())
        except Exception as e:
            st.session_state.mcp_tools = []
            st.error(f"Failed to list tools: {e}")
 
    if st.button("🔄 Refresh tool list"):
        try:
            st.session_state.mcp_tools = run_async(_list_tools())
        except Exception as e:
            st.error(f"Failed to refresh tools: {e}")
 
    tools = st.session_state.mcp_tools
 
    if not tools:
        st.warning("No tools available from the MCP server.")
        return
 
    tool_by_name = {t.name: t for t in tools}
    selected_name = st.selectbox("Select a tool", list(tool_by_name.keys()), key="manual_tool_select")
    selected_tool = tool_by_name[selected_name]
 
    input_schema = clean_schema(selected_tool.inputSchema) or {}
    output_schema = clean_schema(getattr(selected_tool, "outputSchema", None))
 
    # --- Name & description ---
    st.markdown(f"### {selected_tool.name}")
    st.write(selected_tool.description or "_No description provided._")
 
    # --- Input / output schema ---
    schema_cols = st.columns(2)
 
    with schema_cols[0]:
        st.markdown("**Input Schema**")
        st.json(input_schema if input_schema else {"info": "No input parameters."})
 
    with schema_cols[1]:
        st.markdown("**Output Schema**")
        st.json(output_schema if output_schema else {"info": "No output schema provided by this tool."})
 
    st.divider()
 
    # --- Dynamic call form built from the input schema ---
    st.markdown("**Call Tool**")
 
    properties = input_schema.get("properties", {})
    required = set(input_schema.get("required", []))
 
    tool_inputs = {}
 
    if properties:
        for field_name, field_schema in properties.items():
            tool_inputs[field_name] = render_manual_tool_input(
                field_name, field_schema, required, key_prefix=f"manual_{selected_name}"
            )
    else:
        st.caption("This tool takes no parameters.")
 
    if st.button("▶ Call Tool", key=f"manual_call_{selected_name}", type="primary"):
        # Drop empty optional fields so we don't send blanks the tool didn't ask for.
        call_kwargs = {}
        for field_name, value in tool_inputs.items():
            is_empty = value in ("", None, [])
            if field_name not in required and is_empty:
                continue
            call_kwargs[field_name] = value
 
        missing_required = [f for f in required if call_kwargs.get(f) in ("", None, [])]
        if missing_required:
            st.error(f"Missing required field(s): {', '.join(missing_required)}")
        else:
            with st.spinner(f"Calling {selected_name}..."):
                try:
                    output = call_tool(selected_name, **call_kwargs)
                    render_manual_tool_result(selected_name, output)
 
                    with st.expander("Raw output"):
                        st.json(output)
                except Exception as e:
                    st.error(f"Tool call failed: {e}")

MCP_PORT = 8000

def is_mcp_running():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", MCP_PORT)) == 0

def start_mcp_server():
    if is_mcp_running():
        return None
    proc = subprocess.Popen(
        [sys.executable, "mcp_server.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return proc

if "mcp_process" not in st.session_state:
    st.session_state.mcp_process = start_mcp_server()

    if st.session_state.mcp_process is not None:
        atexit.register(st.session_state.mcp_process.terminate)

st.set_page_config(page_title="Spotify MCP Server", layout="centered")
st.title("Spotify MCP Server")
st.caption("LLM decides what Spotify tool to call, calls it within a local FastMCP server, then displays the results.")

if not os.getenv("GEMINI_API_KEY"):
    st.warning("No Gemini key found in environment")


if is_mcp_running():
    st.success("**MCP Server: Running**")
else:
    st.error("**MCP Server: Stopped**")


tab1, tab2 = st.tabs(["Agentic Tools Calls", "Manual Tools Calls"])


with tab1:
    st.subheader("Ask the Spotify Agent")

    st.write("""
    This server interacts with a user's personal Spotify account and
    Spotify's public catalog data.
 
    Available Capabilities:
    - Search Spotify tracks by song name, artist, or keywords.
    - Retrieve the user's most-listened-to tracks over different time ranges.
    - Look up artists.
    - Search for an album and retrieve its full tracklist.
    """)

    user_query = st.text_input("Your Request:", key="agent_query")

    if st.button("Run Query", type="primary") and user_query:
        with st.spinner("Thinking..."):
            try:
                final_text, trace = run_async(run_agent(user_query))
                st.markdown("**Response:**")
                render_agent_response(final_text, trace)

                if trace:
                    st.divider()
                    st.markdown("**Tool Call History:**")
                    with st.expander(f"Tool calls made: {len(trace)}"):
                        for step in trace:
                            st.markdown(f"**Tool:** {step['tool']}")
                            st.caption(f"Input: {json.dumps(step['input'])}")
                            st.json(step["output"])
            except Exception as e:
                st.error(f"LLM failed: {e}")

with tab2:
    render_manual_tools_tab()

            

