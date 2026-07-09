
# Testing Strategy.

My strategy for testing was the establish a baseline for a simple request using SEQUENTIAL requests. 

I then first ran several levels of CONCURRENT requests to eastablish a likely range for rate-limiting. 

Then I input my guess in an algorithm that increased or decreased the concurrency value until it found a likely maximum rate that didn't encounter rate-limiting. I used a two phased approach for this 1) bracket my initial guess by either increasing the value by 2x on success or halving the value on encountering rate limiting. Once a successful sweep and a failed sweep were established I then 2) ran binary search for the concurrency value, stopping once I found a success within 5% of a failure.

I then tried increasing load at several fractions of the concurrency value I found.

I experimented with PROMPT_SIZE to test for input token load.

I then experimented with RESPONSE_SIZE to test for output tokens. Prompt size is easy enough to control the token count. For response size I just asked the model to "respond with X_AMOUNT_OF words".

This gave us a data on a good number of dimensions that could affect rate-limiting.

# Results

The rate-limit seemed to be highly variable! 

NOTE: I looked at the graphs for my tests in GCP but ultimately didn't reference them in the write up. You can see some of my tests and some of the failures in the included snap shots.

## Sequencial Baseline

This ultimately didn't prove very useful. We had very fast response times at a sub-second P95 latency of 0.92s. This wasn't in the same ballpark as P95 latency once we started concurrency testing. I had hoped to use a multiple of this to bound what "success" looked like for our concurrent responses.

## Simple Rate-Limited Query:

My cleanest run of my algorithm gave me 2421. 
(Data in rate_limit file)

My best value was 7500 but that run toppled over later and the process had to be killed. I was doing cooldowns of 10s between bursts to let any buffers clear, but this wasn't enough. I also tried setting a response time cap at 2X the sequential P95 latency. This simply did not work. I removed the cap and increased the cooldown. 


## Prompt Size 

Prompt size has less effect on P95 latency. In the sweep at concurrency=2000 [.639Z.json], all those values stayed very stable, as we would expect if the generation was the compute heavy portion. This sweep was also really interesting in that we had several rate-limit errors for some of the mid-sized runs then they dissapeared for later, larger prompt sizes. 
I did have a stable run at 500 for some smaller prompt sizes so that is likely in safe realm.

## Response Size

I had some interesting results for this. 500 was the safest level I tested [.131Z.json]. However in the 750 parallel value run [.131Z.json], I encountered rate limiting at 1000 words, then had successes all the way up to 20,000 words. Perhaps something else was going on at that time. I did notice the request time being (4.84s/6.77s/15.21s) in the tests before the rate-limit hit, which spiked to 90.41s, then it dropped back to (16.82s/44.56s/10.44s/10.30s) so it seems like after a rate-limit hit the there is some variability in response time before it stabilizes again for those bigger, later, responses.

# Gemini Model Quirks
I noticed when we hit rate-limiting this immediately affects our throughput (response_size sweep) for subsequent tests. This felt like a machine problem so increased the cool down between burst tests. Interestingly, the throughput recovers within a minute or two with even larger response sizes. So there is likely a Transactions Per Minute component.

# Decisions Made

I assumed since the name of the methods are "ask_generic_question" that the questions will be generic and do not need "thinking_tokens". This saves costs.

Burst instead of sustained concurrency. I chose to test for burst concurrency because it was the simplest to test for in this context. 

I chose to use the same prompt over and over. If there is caching in any of the layers during my test that will skew results. I could run with 100 different simple prompts that I rotate through, but that seemed like overkill.


## Parameters I Didn't Use
response_logprobs and logprobs aren't needed in the Gemini call since together.py doesn't seem to have candidate response variability. I though it might be a required field for Together but it is not. It would probably be better to remove it from the together.py call to reduce data transmission overhead.
cached_content- not likely useful for simple questions.
safety_settings- hopefully don't want to change this.
max_output_token - this should almost certainly be set depending on our expected workload.

# Before and In Production
1. Confirm with users what the actual workload is and how the integration will be used. There was variance in both [throughput] and [rate-limit threshold] depending on the tokens sent, and the tokens returned. If we had a consistent expected workload in/out then we could optimize the concurrency further.
2. I would want to test/know what effect having multiple workers running against our cloud resources would have. It should impact the concurrency value, and in a resilient system we should have multiple pods deployed. I suppose we could also have some pods on standby to take over instead of having then active, that would allow a single pod to control the parallel calls while also being resilient.
3. I want to see if there are any rate limits on any larger time scales (per hour or per day). Testing for this would be priority.

4. I would want to determine if the load changes based on time of day, maybe third-party users of Gemini changes the max concurrency we are getting.
5. I would monitor and keep an eye on latency from requests distributed globally.



# Things I didn't do that I would before Prod
I would need to test for sustained concurrency because that is a possible avenue for prod traffic. This was the biggest path I didn't test for.