# Data Provenance

## Processed Dataset: energy_panel_clean.csv

- **Rows:** 1,817 (country-year observations)
- **Countries:** 79 sovereign nations
- **Years:** 2000–2022
- **Source:** Our World in Data — Global Energy Repository
- **Licence:** CC BY 4.0 (free to use with attribution)
- **Download URL:** https://github.com/owid/energy-data
- **Citation:** Ritchie H., Rosado P., Roser M. (2023). Energy. OurWorldInData.org

## Primary Sources (upstream of OWID)
- Energy Institute Statistical Review of World Energy (2024)
- International Energy Agency (IEA)

## Variable Definitions

| Column | Description | Unit |
|---|---|---|
| country | Country name | — |
| iso_code | ISO 3166-1 alpha-3 code | — |
| year | Calendar year | — |
| renewable_share | Renewable energy as % of total final energy consumption | % |
| fossil_share | Fossil fuels as % of TFEC | % |
| coal_share | Coal as % of TFEC | % |
| solar_share | Solar PV as % of TFEC | % |
| wind_share | Wind as % of TFEC | % |
| hydro_share | Hydropower as % of TFEC | % |
| carbon_intensity | CO₂ intensity of electricity generation | gCO₂/kWh |
| energy_per_capita | Total primary energy per person | kWh/person |
| elec_demand_pc | Electricity demand per person | MWh/person |
| gdp_per_capita | GDP per capita (constant 2015 USD) | USD |
| population | Total population | Persons |

## Exclusions from Raw Data
- Aggregate entities: World, Africa, Asia, Europe, regional groups, income groups
- Countries with missing target variable (renewable_share) for all years
- Listwise deletion: rows missing any predictor in the model used

## Note on Target Leakage
Solar share, wind share, and hydropower share are sub-components of the target variable (renewable_share). They are included in the dataset for completeness and for Model A (literature comparability) but are EXCLUDED from Model B (the primary analytical model). See Section 3.2 of the manuscript.
