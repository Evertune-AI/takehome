## Notes

- Since I'm more of a frontend specialist, if I were asked to do this IRL, I'd ask a backend specialist to talk through the overall requirements with me and then gut check my overall plan once I created it. I'm using claude as a stand-in for that but normally I like to be the one gut-checking the AI, not the other way around.
- I'm also rusty on python project scaffolding so relying on claude to help with that as well. Specifically: on my machine, homebrew's python blocks the global `pip install`, so claude set up a local virtual environment for me to work in. Also had it set up a smoke test for me to test that my llm class was working as expected.
- Some challenges with mapping the concepts from Together to Gemini. Unclear if Gemini `candidates_token_count` is what we're looking for as output, or if that's only a piece of it. As far as I can tell, it seems like we need candidates and thinking tokens to get the total output tokens.
