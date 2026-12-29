Hey everyone,
Module 1 data collection is completely done and checked. We have all 16 sessions recorded (P1 to P4 across all four conditions: glasses/no glasses, bright/low light) with zero mixed clip IDs.
How to set up your folder for Module 2:
1.	Just pull the latest main branch to get the scripts and the summary CSVs (blink_intervals.csv and sample_summary.csv).
2.	landmarks.csv is too big for GitHub (364 MB), so I've uploaded Group05_U1.zip to Google Drive here: https://drive.google.com/drive/folders/1_ywV22-aWorCwSmvnevQc094kEqTbodX
3.	Unzip it and drop landmarks.csv into data_module/exports/.
4.	Please don't try to commit landmarks.csv or the zip file to Git (they're already in .gitignore).
Quick heads-up before you start training:
•	P1 and P3 have the cleanest face tracking overall.
•	When reading blink_intervals.csv (949 intervals), make sure to filter out the 0.000s single-frame spikes and any rows starting at frame 0 since those are cut off.
•	P2 glasses_low (held_blink) and P4 glasses_low (normal_blink) barely triggered any blink intervals—probably because of glare/low-light shifting the EAR threshold—so keep an eye on those two during your baseline runs.
Everything's submitted on the portal too. Let me know if you have any trouble accessing the Drive folder!
— Qais
