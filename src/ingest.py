import json
import os
import subprocess
import tweepy

def fetch_x_history(username, bearer_token=None, mock_file=None, limit=20):
    if mock_file and os.path.exists(mock_file):
        with open(mock_file, "r") as f:
            return json.load(f)

    client = tweepy.Client(bearer_token=bearer_token)
    user = client.get_user(username=username, user_fields=["created_at", "public_metrics"])
    tweets = client.get_users_tweets(
        id=user.data.id,
        max_results=limit,
        tweet_fields=["created_at", "public_metrics", "referenced_tweets"]
    )
    return [
        {
            "id": str(t.id),
            "text": t.text,
            "media_url": None,
            "created_at": str(t.created_at)
        }
        for t in (tweets.data or [])
    ]

def extract_media(media_url, post_id, out_dir="media"):
    video_path = os.path.join(out_dir, f"{post_id}.mp4")
    audio_path = os.path.join(out_dir, f"{post_id}.wav")
    frames_dir = os.path.join(out_dir, f"{post_id}_frames")
    os.makedirs(frames_dir, exist_ok=True)

    subprocess.run(["yt-dlp", "-f", "mp4", "-o", video_path, media_url], check=True)
    subprocess.run(["ffmpeg", "-y", "-i", video_path, "-ar", "16000", "-ac", "1", audio_path], check=True)
    subprocess.run(["ffmpeg", "-y", "-i", video_path, "-vf", "fps=1", f"{frames_dir}/frame_%03d.jpg"], check=True)

    return video_path, audio_path, frames_dir
