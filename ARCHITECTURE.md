# AI Travel Planner

The main flow begins with destination and budget. The next stage handles destination-filtered faiss search. The output is itinerary and supporting passages.

~~~mermaid
flowchart TD
    A["Destination and budget"] --> B["Destination-filtered FAISS search"]
    B --> C["Itinerary and supporting passages"]
~~~

## Walkthrough

Try an unsupported city first, then a listed city such as Tokyo. The first should stop before any provider request.

## Verification

Seven offline tests passed. They exercise setup, all listed destinations, aliases, an unsupported city and prompt isolation with simulated search and provider responses.
