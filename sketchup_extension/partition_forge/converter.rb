# Builds native SketchUp geometry from a .p2s file: one group per part, nested in named groups.
require 'json'

module PartitionForge
  module Converter
    MM = 1.0 / 25.4      # SketchUp works in inches internally
    # SketchUp drops edges shorter than about 0.03 mm, so parts are drawn 100x and scaled back.
    K = 100.0
    module_function

    def import(model, path)
      data = JSON.parse(File.read(path, mode: 'r:UTF-8'))
      raise 'Not a Partition Forge file.' unless data['format'] == 'partition-forge'
      build(model, data)
    end

    def build(model, data)
      model.start_operation('Import partition', true)
      root = model.active_entities.add_group
      root.name = data['name'].to_s.empty? ? 'Partition' : data['name']
      folders = {}
      open_parts = []
      data['parts'].each do |p|
        folder = folders[p['group']] ||= new_group(root.entities, p['group'])
        g = draw(folder.entities, p)
        unless solid?(g)
          if p['sheet']                         # redraw from the checked triangle mesh
            g.erase!
            g = new_group(folder.entities, p['name'])
            mesh(g.entities, p['mesh'])
            finish(g)
          end
          open_parts << p['name'] unless solid?(g)
        end
        g.name = p['name']
        g.material = material(model, p['material'])
        g.transformation = Geom::Transformation.new(matrix(p['transform']))
        g.set_attribute('partition_forge', 'category', p['category'])
        (p['estimated'] || {}).each { |k, v| g.set_attribute('partition_forge', "estimated_#{k}", v.to_s) }
        g.hidden = true if p['visible'] == false
      end
      units(model)
      model.commit_operation
      { parts: data['parts'].size, open: open_parts, root: root }
    rescue StandardError
      model.abort_operation
      raise
    end

    def new_group(entities, name)
      g = entities.add_group
      g.name = name
      g
    end

    def draw(entities, p)
      g = new_group(entities, p['name'])
      if p['sheet']
        begin
          sheet(g.entities, p['sheet'])
        rescue StandardError
          g.entities.clear!
          mesh(g.entities, p['mesh'])
        end
      else
        mesh(g.entities, p['mesh'])
      end
      finish(g)
      g
    end

    def finish(g)
      g.entities.transform_entities(Geom::Transformation.scaling(ORIGIN, 1.0 / K), g.entities.to_a)
    end

    def solid?(g)
      g.respond_to?(:manifold?) ? g.manifold? : true
    end

    def pt(v, z = nil)
      Geom::Point3d.new(v[0] * MM * K, v[1] * MM * K, (z || v[2] || 0.0) * MM * K)
    end

    # Flat face with native arcs and curves, holes removed, then Push/Pull to thickness.
    def sheet(ents, s)
      z = -s['thickness'] / 2.0
      face = ents.add_face(loop_edges(ents, s['outline'], z))
      raise 'outline' unless face
      s['holes'].each do |h|
        f = ents.add_face(loop_edges(ents, h, z))
        f.erase! if f && f.valid?
      end
      face = ents.grep(Sketchup::Face).max_by(&:area)
      face.reverse! if face.normal.z < 0
      face.pushpull(s['thickness'] * MM * K)
    end

    def loop_edges(ents, segs, z)
      if segs.size == 1 && segs[0]['kind'] == 'circle'
        c = segs[0]
        n = [[c['pts'].size - 1, 24].max, 180].min
        return ents.add_circle(pt(c['c'], z), Geom::Vector3d.new(0, 0, 1), c['r'] * MM * K, n)
      end
      segs.flat_map do |q|
        pts = q['pts'].map { |v| pt(v, z) }
        q['kind'] == 'line' ? [ents.add_line(pts[0], pts[-1])] : ents.add_curve(pts)
      end
    end

    # Closed triangle mesh -> clean faces: lines between flat triangles are removed, curved ones softened.
    def mesh(ents, m)
      pm = Geom::PolygonMesh.new(m['v'].size, m['t'].size)
      ix = m['v'].map { |v| pm.add_point(pt(v)) }
      m['t'].each { |t| pm.add_polygon(ix[t[0]], ix[t[1]], ix[t[2]]) }
      ents.add_faces_from_mesh(pm, 0)
      drop = []
      ents.grep(Sketchup::Edge).each do |e|
        f = e.faces
        next unless f.size == 2
        a = f[0].normal.angle_between(f[1].normal)
        if a < 0.0008
          drop << e
        elsif a < 0.40
          e.soft = true
          e.smooth = true
        end
      end
      ents.erase_entities(drop) unless drop.empty?
    end

    def matrix(t)
      m = t.dup
      [12, 13, 14].each { |i| m[i] = m[i] * MM }
      m
    end

    def material(model, m)
      found = model.materials[m['name']]
      return found if found
      x = model.materials.add(m['name'])
      x.color = Sketchup::Color.new(*m['rgb'])
      x.alpha = m['alpha'].to_f
      x
    end

    def units(model)
      o = model.options['UnitsOptions']
      o['LengthFormat'] = 0
      o['LengthUnit'] = 2
      o['LengthPrecision'] = 1
    rescue StandardError
      nil
    end

    # Unattended run started by the web app: draw, save, report, close.
    def batch(src, out, status)
      model = Sketchup.active_model
      model.entities.clear!
      r = import(model, src)
      model.active_view.zoom_extents
      raise 'the file could not be saved' unless model.save(out)
      write(status, ok: true, parts: r[:parts], not_solid: r[:open])
    rescue StandardError => e
      write(status, ok: false, error: e.message)
    ensure
      UI.start_timer(0.5, false) { Sketchup.quit }
    end

    def write(path, h)
      File.write("#{path}.tmp", JSON.generate(h))
      File.rename("#{path}.tmp", path)
    end
  end
end
