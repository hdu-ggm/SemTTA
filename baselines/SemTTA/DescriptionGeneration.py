import pandas as pd
import numpy as np

meta_file = 'sd_meta_with_pois.csv'
adj_file = 'sd_rn_adj.npy'
output_file = 'sd_station_descriptions.csv'

station_meta = pd.read_csv(meta_file)
adj_matrix = np.load(adj_file)

direction_map = {'N': 'North', 'S': 'South', 'E': 'East', 'W': 'West'}


def generation_description(idx, row, adj_matrix, id_list, threshold = 0.2):
    county = row['County']
    fwy = row['Fwy']
    direction = direction_map.get(str(row['Direction']).strip(), row['Direction'])
    lanes = row['Lanes']
    lat, lng = row['Lat'], row['Lng']
    sensor_type = row['Type']
    res, work, comm, trans = row['Residential'], row['Workplace'], row['Commercial'], row['Transport']

    # Compose description
    description = (
        f"It is located in {county} County, California, on highway {fwy}, heading {direction}. "
        f"The road segment has {lanes} lanes and is monitored by a {sensor_type} sensor. "
        f"The geographic coordinates are ({lat:.4f}, {lng:.4f})."
        f"Regarding the surrounding environment, there are {res} residential points, "
        f"{work} workplaces, {comm} commercial facilities, and {trans} transport."
    )
    return description

id_list = station_meta['ID']
descriptions = []

for idx, row in station_meta.iterrows():
    desc = generation_description(idx, row, adj_matrix, id_list)
    descriptions.append(desc)

data_dict = {'ID': id_list, 'description': descriptions}
df = pd.DataFrame(data_dict)
df.to_csv(output_file, index = False, encoding='utf-8-sig')