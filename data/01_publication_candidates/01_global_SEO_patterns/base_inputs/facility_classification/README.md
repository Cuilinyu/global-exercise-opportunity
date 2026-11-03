# Facility tag standard

final_137_facility_tags.csv contains the 137 included OSM key–value rules extracted from osm_sport_tags_deepseek(1).csv. In the source table, sport_rank values 3, 2 and 1 represent high-, medium- and low-intensity sports, respectively; 0 denotes exclusion. The full source table uses GB18030 encoding.

Original tag spellings are retained. grass is assigned to low intensity; fitness_centre and fitness_station are assigned to medium intensity. Match both OSM keys and values when applying the rules.

The no_grass_facility_layers subdirectory uses a different, 128-rule extraction definition. Those existing spatial outputs were not regenerated using this 137-entry standard.
