* Fixed rare NaN simulation states on generated terrains by splitting the terrain border into triangles of at
  most 2 m in :meth:`~isaaclab.terrains.TerrainGenerator._add_terrain_border`. Each border strip was two triangles
  over 100 m long, on which Newton's box-versus-triangle contact could return contact points tens of metres away.
