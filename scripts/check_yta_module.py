import youtube_transcript_api as yta

print("module_path:", getattr(yta, "__file__", "unknown"))
print("has_YouTubeTranscriptApi:", hasattr(yta, "YouTubeTranscriptApi"))

api_cls = getattr(yta, "YouTubeTranscriptApi", None)
print("api_class:", api_cls)
print("has_get_transcript:", hasattr(api_cls, "get_transcript") if api_cls else False)
print("api_attrs_sample:", [a for a in dir(api_cls) if "transcript" in a.lower()] if api_cls else [])
