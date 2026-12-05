Some files like the reprots and the data were removed from the repo, only the working has been added


/reports
This folder contains the time-stamped evaluation runs, so you can see the progression of the improvement of the pipeline over time
The trendlogs are in .csv or .json format

/config
This reads your settings file safely and passes the variables to your main code

/config/settings
This is the configuration file that contains the options like model names in plain text

/src
This holds the primary python code containing the logic

/src - config
This loads the environmental variables
Makes sure all the settings are correct before running
Connects your main code to the settings file so it can use them

/src - __init__
This tells python that this code can be reused

/src/components
This will contain all the files, individual ones that handle different part of the tasks

- ingestion 
This has all the code for reading and parsing the pdfs
- retrievers 
This has all the code for retrieving the infromation from the database
- query_engine
This has all the code for combining the above two gives it to the model to then get an answer

/src/evaluation
This will contain the script to grade AI's response

- __init__
- ragas_evaluation
This will automatically grade the answers

/notebooks
This holds the playground for different variations of the code

/eval_data
This holds the test questions and evaluation datasets

env - api keys
gitignore - which files to ignore to avoid releasing private information online
requirements - all the external python software packages needed
main - the start button, entry point to kickoff the application
