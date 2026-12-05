# this is a simple custom langchain chat model which rotates api keys if one hits the limit
# this will do a full pass of all the keys in the pool and then wait for a cool-off period if all of the keys hit the limit
from langchain_core.language_models.chat_models import BaseChatModel # this is a template for creating our own chat model
from langchain_core.outputs import ChatGeneration, ChatResult # these are langchain classes used to format the responses
# chatgeneration - just the resposne from the model, chatresult - responseS and the metadata
from langchain_core.messages import ChatMessage # this lets you define roles in the messages
from google import genai
import time

class ContinuousRotatingModel(BaseChatModel): # this means you will follow langchain expected structure for creating this model
    api_keys : list # this is an attibute that is defined in the class
    current_index : int = 0 # key number

    # there are some methods that you must define when creating a model, user facing commands use this
    def _generate(self, messages, stop=None, *args, **kwargs): 
        prompt_text = messages[0].content #cause the message will be in the form of a ChatMessage so only take the content

        # kwargs - these are the additional parameters that need to be defined like temperature, max_tokens etc
        # messages - sent to the model like the role and content
        # stop - conditions that should lead to stopping the answer generation
        while True:
            for _ in range(len(self.api_keys)): ## this will treat all the api keys the same, and does not address them as 1st, 2nd etc
                key = self.api_keys[self.current_index]
                client = genai.Client(api_key=key)

                try: 
                    response = client.models.generate_content(
                        model="gemini-3.1-flash-lite",
                        contents=prompt_text
                    )# send a message

                    return ChatResult(generations=
                        [ChatGeneration(message=ChatMessage(role="assistant", content=response.text))] 
                        )

                except Exception as error:
                    # check for the resource exhausted error if not raise it
                    # if yes change the key
                    if "429" in str(error) or "RESOURCE_EXHAUSTED" in str(error):
                        print(f"\nLimit hit on the key of index {self.current_index}, waiting for 10 seconds and switching to a different key....\n")

                        self.current_index = (self.current_index + 1) % (len(self.api_keys))
                        time.sleep(10)

                    else:
                        raise error

            print("Now that all the keys limits have been exhausted, there will be a cool-off period of a 1 minute 20 seconds")
            time.sleep(80)
            ## this is only triggered if in a single call all three keys exhaust not when all 3 exhaust in different
                
        # if every key from the list fails then this error
        raise RuntimeError("All keys in your pool have exhausted their limit")

    @property
    def _llm_type(self) -> str:
        return "continuous_rotating_model"
                
                
            
