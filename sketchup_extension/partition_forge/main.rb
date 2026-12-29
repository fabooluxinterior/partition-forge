require 'sketchup.rb'
require File.join(File.dirname(__FILE__), 'converter')

module PartitionForge
  def self.import_dialog
    path = UI.openpanel('Open a Partition Forge file', '', 'Partition Forge|*.p2s||')
    return unless path
    r = Converter.import(Sketchup.active_model, path)
    Sketchup.active_model.active_view.zoom_extents
    msg = "#{r[:parts]} parts added."
    msg += "\n#{r[:open].size} could not be closed into solids:\n#{r[:open].join("\n")}" unless r[:open].empty?
    UI.messagebox(msg + "\n\nUse File > Save to keep it as a .skp file.")
  rescue StandardError => e
    UI.messagebox("This file could not be imported.\n#{e.message}")
  end

  unless file_loaded?(__FILE__)
    UI.menu('Extensions').add_item('Import Partition Forge Model...') { import_dialog }
    file_loaded(__FILE__)
  end
end
