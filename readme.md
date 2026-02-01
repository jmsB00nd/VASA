# Dockerized ETL Project

This project automates a simple  ETL (Extract, Transform, Load) process using Docker containers. The project comprises two main components:

1. **ETL Script**: Extracts data from a PostgreSQL database, processes it, and loads it into a structured format.
2. **Report Extraction**: Copies the generated report from a specified location within the Docker container.

## Project Structure


# Project Structure

The project is organized as follows:

    docker-compose.yml
    run
    +---Project
        auto.sh
        fix.py
        run_history.log

    +---Data
        +---Client
                address.csv
                first_names.csv
                last_names.csv

        +---District
                district_names.csv

        +---Entreprise
                entreprise_names.csv

    +---ENONCE
            ennonce.docx

    +---FILES
            A_3221_db.sql
            B_3240_db.sql
            b_5000_db.sql
            commit.sql
            c_1200_db.sql
            C_3220_db.sql

    +---OUT
    +---Report
            generate_report.py
            report.pdf


    +---REPORT_DATA
        +---COMPARAISON_GRAPHS
                1.py
                2.py
                3.py
                4.py
                Figure_1C.png
                Figure_2C.png
                Figure_3C.png
                Figure_4C.png

        +---GRAPHS
                1.py
                2.py
                3.py
                4.py
                Figure_1.png
                Figure_2.png
                Figure_3.png
                Figure_4.png

    +---SCRIPTS
            change.sh
            db_script.sh
            generate_dbs.sh
            NUL
            run_history.log

    +---TALEND_GENERATED_CODE
        +---AppelOffreJoin
        +---ClientMerge
        +---DistrictJoin
        +---EntrepriseExtract
        +---FactureJoin
        +---lib
        +---Pipeline
        +---RegionExtract
        +---Status_AffaireExtract
        +---Status_Facture
        +---xQ1
        +---xQ2
        +---xQ3
        +---xQ4
        +---xQ5
        +---xQ6
        +---xQ7
        +---xQ8
        +---xQ9
        +---xQC1
        +---xQC2
        +---xQC3
        +---xQC4
        +---xQC5
        +---xQC6
        +---xQC7
        +---xQC8
        +---xQC9



## Description of Directories and Files

- **docker-compose.yml**: Defines and manages the multi-container Docker application.
- **run**: Contains The Docker script necessary to execute the project.
- **Project**: Main directory containing all project-related files and folders.
  - **auto.sh**: Script for automated pipeline from extraction to report generation.
  - **fix.py**: Python script for fixing issues related to deployment where some csv files had shifted rows.
  - **run_history.log**: Log file for tracking runs.
  - **Data**: Contains CSV files with data used in the project.
    - **Client**: Client-related data files.
    - **District**: District-related data file.
    - **Entreprise**: Enterprise-related data file.
  - **ENONCE**: Documentation files.
  - **FILES**: SQL files used for database interactions.
  - **OUT**: Output directory (contains generated results).
  - **Report**: Contains scripts and files related to report generation.
  - **REPORT_DATA**: Contains scripts and images for graphs and comparisons.
  - **SCRIPTS**: Shell scripts for various tasks.
  - **TALEND_GENERATED_CODE**: Contains auto-generated code from Talend.



