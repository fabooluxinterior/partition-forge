# Partition Forge importer: loads the extension into SketchUp's Extension Manager.
require 'sketchup.rb'
require 'extensions.rb'

module PartitionForge
  unless file_loaded?(__FILE__)
    ext = SketchupExtension.new('Partition Forge Importer', File.join(File.dirname(__FILE__), 'partition_forge', 'main'))
    ext.description = 'Opens Partition Forge .p2s files as native, separately editable SketchUp groups.'
    ext.version = '1.0.0'
    ext.creator = 'Partition Forge'
    Sketchup.register_extension(ext, true)
    file_loaded(__FILE__)
  end
end
