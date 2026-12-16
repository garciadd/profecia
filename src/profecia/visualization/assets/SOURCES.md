# Cartographic sources

- Natural Earth `ne_110m_admin_0_countries.geojson`, sourced from the Natural Earth vector distribution maintained by nvkelso.
- `ne_110m_land.geojson` is retained from the original user-supplied package.
- Natural Earth data are public domain. The bundled geometry is used for background maps and continental assignment.
- The Europe/Asia boundary follows the explicit operational convention in splitting/geography.py. It is saved with each partition set.
- Natural Earth CONTINENT assigns islands. French Southern Territories use an explicit Africa convention; Greenland follows North America. Indonesia follows Asia in this source; New Guinea and Australia follow Oceania.
- The 1:110m geometry omits some small islands. Coastal centers within the implemented 60 km tolerance are recorded as coastal_nearest_polygon for review. Unresolved centers require an explicit override before publication.
- Land buffers use the eligible-cell graph with eight neighbors. Water-crossing segments and excluded cells interrupt graph connectivity. Simplified coastlines limit subpixel precision.
