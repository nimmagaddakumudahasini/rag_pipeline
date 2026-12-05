import os ## for fetching api keys
import yaml ## to read the yaml files and parse them\
from dotenv import load_dotenv ## this loads the env variables so they can be fetched by the os functions
load_dotenv()

class SettingsLoader:
    def __init__(self, config_path="config/settings.yaml"):
        ## this function here will run automatically even without having to purposefully running it every time
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

    def get(self, section, key):
        return self.config.get(section, {}).get(key) ## this will take all the keys in a particular section as it says {} and then further get the key's value through another get call

    @property
    def gemini_api_key(self):
        self.key = os.getenv("GEMINI_EVAL_KEY_1")
        return self.key
    
settings = SettingsLoader()