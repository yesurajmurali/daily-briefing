"""One-time YouTube OAuth: prints a refresh token to store as a GitHub Secret.

Usage (from the project root, with the venv active):
    python scripts/yt_auth.py --client-secrets client_secret.json
    # or: set YT_CLIENT_ID and YT_CLIENT_SECRET, then
    python scripts/yt_auth.py

Before running:
- Google Cloud console: enable "YouTube Data API v3", create an OAuth client
  of type "Desktop app".
- OAuth consent screen: set publishing status to "In production". In
  "Testing", refresh tokens expire after 7 days and daily runs will break.
- Sign in with the Google account that owns the target YouTube channel.

The token is printed once; it is not written to disk.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, "src")

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--client-secrets", help="OAuth client JSON downloaded from Google Cloud")
    parser.add_argument("--profile", default="de_b2_c1", help="profile whose refresh_token_env to print")
    args = parser.parse_args()

    from google_auth_oauthlib.flow import InstalledAppFlow

    from dailybriefing.net import prefer_ipv4

    prefer_ipv4()

    if args.client_secrets:
        flow = InstalledAppFlow.from_client_secrets_file(args.client_secrets, SCOPES)
    else:
        client_id, client_secret = os.getenv("YT_CLIENT_ID"), os.getenv("YT_CLIENT_SECRET")
        if not client_id or not client_secret:
            print("Provide --client-secrets or set YT_CLIENT_ID and YT_CLIENT_SECRET.", file=sys.stderr)
            return 1
        flow = InstalledAppFlow.from_client_config(
            {"installed": {"client_id": client_id, "client_secret": client_secret,
                           "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                           "token_uri": "https://oauth2.googleapis.com/token",
                           "redirect_uris": ["http://localhost"]}},
            SCOPES,
        )

    creds = flow.run_local_server(port=0, access_type="offline", prompt="consent", open_browser=True)
    if not creds.refresh_token:
        print("No refresh token returned; revoke the app's access and try again.", file=sys.stderr)
        return 1

    try:
        from dailybriefing.config import load_profile

        env_name = load_profile(args.profile).youtube.refresh_token_env
    except Exception:
        env_name = "YT_REFRESH_TOKEN_<PROFILE>"
    print(f"\nStore this as the GitHub Secret {env_name} (and in your local .env):\n")
    print(creds.refresh_token)
    return 0


if __name__ == "__main__":
    sys.exit(main())
