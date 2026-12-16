# Authenticated local semantic review

`run_local_semantic_review.py` accepts loopback-only OpenAI-compatible reviewer
endpoints. For an endpoint that requires bearer authentication, set
`BCNLT_LOCAL_REVIEW_API_KEY` in the process environment before starting the
review command. The client adds it as an HTTP `Authorization: Bearer` header.

The key is read when each request is sent. It is not included in the reviewer
manifest, decision ledger, failure ledger, or response files. Do not put the key
in command-line arguments, model names, or review artifacts.

To use a reviewer server on another BossCrafts computer, forward its loopback
port over SSH and keep the local reviewer URL set to `http://127.0.0.1:<port>`.
The review client rejects non-loopback URLs; it does not send the key to a
public or LAN endpoint.
