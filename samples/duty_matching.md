# Duty → topic matching

28 hand-labelled duties (`data/eval/duty_topics.json`), worded as real job ads word them; 6 have no fitting topic.

| Matcher | Correct | Duties with a topic found | Wrong topic picked |
|---|---|---|---|
| Keywords only (offline) | 9/28 | 3/22 | 0 |
| Keywords + claude | 28/28 | 22/22 | 0 |

| Duty | Expected | Keywords | Keywords + LLM | How |
|---|---|---|---|---|
| Check that applicants are old enough to qualify for the pension | eligibility_age | — | eligibility_age | llm |
| Confirm the age of elderly applicants before approving their pension | eligibility_age | — | eligibility_age | llm |
| Tell beneficiaries how much pension they will receive every month | pension_amount | — | pension_amount | llm |
| Inform pensioners about the amount credited to them each month | pension_amount | — | pension_amount | llm |
| Assess whether a family's annual earnings are below the permitted ceiling | income_limit | — | income_limit | llm |
| Screen applicants on the basis of family earnings | income_limit | — | income_limit | llm |
| Ensure each application carries the supporting certificates | required_documents | — | required_documents | llm |
| Scrutinise the papers submitted with each application | required_documents | — | required_documents | llm |
| Explain to families how much money they get to build a house | assistance_amount | — | assistance_amount | llm |
| Brief beneficiaries on the subsidy released for house construction | assistance_amount | — | assistance_amount | llm |
| Make sure forms reach the block office before the last date | application_window_days | — | application_window_days | llm |
| Track deadlines for submitting housing applications | application_window_days | — | application_window_days | llm |
| Make households aware of their entitlement to 100 days of wage work a year | guaranteed_days | — | guaranteed_days | llm |
| Explain the annual work entitlement of rural households under the Act | guaranteed_days | — | guaranteed_days | llm |
| Ensure work is allotted within the prescribed period after a demand is made | work_provision_days | — | work_provision_days | llm |
| Arrange employment for workers soon after they ask for it | work_provision_days | — | work_provision_days | llm |
| Enrol households and hand over their employment cards on time | job_card_issue_days | — | job_card_issue_days | llm |
| Process registration requests and distribute worker cards | job_card_issue_days | — | job_card_issue_days | llm |
| Help labourers apply for at least two weeks of work at a stretch | minimum_work_days | — | minimum_work_days | llm |
| पेंशन के आवेदकों की न्यूनतम आयु की जाँच करना | eligibility_age | eligibility_age | eligibility_age | keywords |
| लाभार्थियों को मासिक पेंशन की जानकारी देना | pension_amount | pension_amount | pension_amount | keywords |
| 15 दिन के भीतर जॉब कार्ड जारी करना | job_card_issue_days | job_card_issue_days | job_card_issue_days | keywords |
| Handle citizen grievances about delays | — | — | — | llm: none |
| Maintain muster rolls at the worksite | — | — | — | llm: none |
| Organise social audits in the gram sabha | — | — | — | llm: none |
| Prepare monthly progress reports for the block office | — | — | — | llm: none |
| Upload geo-tagged photos of houses at each construction stage | — | — | — | llm: none |
| Coordinate with bank officials for timely payment of wages | — | — | — | llm: none |
