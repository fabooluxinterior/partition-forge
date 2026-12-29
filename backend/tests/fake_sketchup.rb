# Stand-in for the SketchUp API: records geometry so scale, holes, thickness and placement can be checked
# without SketchUp. It does NOT prove SketchUp's own face-merging behaviour.
require 'json'
$loaded = {}
def file_loaded?(f) = $loaded[f]
def file_loaded(f) = $loaded[f] = true
module Geom
  Point3d = Struct.new(:x, :y, :z)
  class Vector3d < Struct.new(:x, :y, :z)
    def angle_between(o)
      d = x * o.x + y * o.y + z * o.z
      Math.acos((d / (len * o.len)).clamp(-1, 1))
    end
    def len = Math.sqrt(x * x + y * y + z * z)
  end
  class Transformation
    attr_reader :m
    def initialize(m) = @m = m
    def self.scaling(_o, s) = new([s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0, 0, 0, 0, 1])
  end
  class PolygonMesh
    attr_reader :pts, :polys
    def initialize(*) = (@pts, @polys = [], [])
    def add_point(p) = (@pts << p; @pts.size)
    def add_polygon(*i) = @polys << i
  end
end
ORIGIN = Geom::Point3d.new(0, 0, 0)
module Sketchup
  Color = Struct.new(:r, :g, :b)
  class Edge
    attr_accessor :soft, :smooth, :faces, :pts
    def initialize(p) = (@pts, @faces = p, [])
  end
  class Face
    attr_accessor :loop, :holes, :thick, :normal, :dead
    def initialize(l, n) = (@loop, @normal, @holes, @thick = l, n, [], 0)
    def shoelace = @loop.each_with_index.sum { |a, i| b = @loop[(i + 1) % @loop.size]; a.x * b.y - b.x * a.y } / 2
    def area = shoelace.abs - @holes.sum(&:area)
    def erase! = @dead = true
    def valid? = !@dead
    def reverse! = @normal = Geom::Vector3d.new(-@normal.x, -@normal.y, -@normal.z)
    def pushpull(t) = @thick = t
  end
  class Entities
    attr_reader :items, :scale
    def initialize = (@items, @scale = [], 1.0)
    def add_group = Group.new.tap { |g| @items << g }
    def grep(c) = @items.grep(c)
    def to_a = @items
    def clear! = @items.clear
    def add_line(a, b) = Edge.new([a, b])
    def add_curve(p) = [Edge.new(p)]
    def add_circle(c, _n, r, n)
      p = (0..n).map { |i| t = 2 * Math::PI * i / n; Geom::Point3d.new(c.x + r * Math.cos(t), c.y + r * Math.sin(t), c.z) }
      [Edge.new(p)]
    end
    def add_face(edges)
      l = edges.flat_map { |e| e.pts[0..-2] }
      edges.each_cons(2) { |a, b| raise 'gap' if (a.pts[-1].x - b.pts[0].x).abs + (a.pts[-1].y - b.pts[0].y).abs > 1e-3 }
      f = Face.new(l, Geom::Vector3d.new(0, 0, -1))
      big = grep(Face).max_by(&:area)
      big ? big.holes << f : @items << f
      f
    end
    def add_faces_from_mesh(m, _s)
      e = {}
      m.polys.each do |i|
        a, b, c = i.map { |k| m.pts[k - 1] }
        u, v = [b, c].map { |q| [q.x - a.x, q.y - a.y, q.z - a.z] }
        n = Geom::Vector3d.new(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        f = Face.new([a, b, c], n)
        @items << f
        i.each_with_index { |p, k| q = i[(k + 1) % 3]; (e[[p, q].minmax] ||= Edge.new([p, q])).faces << f }
      end
      @open = e.values.count { |x| x.faces.size != 2 }
      @items.concat(e.values)
    end
    attr_reader :open
    def erase_entities(d) = (@erased = d.size)
    def transform_entities(t, _e) = @scale *= t.m[0]
    def volume
      return (grep(Face)[0].area * grep(Face)[0].thick * @scale**3).abs if grep(Face).size == 1
      grep(Face).sum { |f| a, b, c = f.loop; (a.x * (b.y * c.z - b.z * c.y) - a.y * (b.x * c.z - b.z * c.x) + a.z * (b.x * c.y - b.y * c.x)) / 6 } * @scale**3
    end
  end
  class Group
    attr_accessor :name, :material, :transformation, :hidden
    def entities = @entities ||= Entities.new
    def manifold? = (entities.open || 0).zero?
    def set_attribute(*) = nil
    def erase! = nil
  end
  class Material; attr_accessor :color, :alpha; end
  class Materials < Hash
    def add(n) = self[n] = Material.new
  end
  class Model
    def active_entities = @e ||= Entities.new
    def materials = @m ||= Materials.new
    def options = { 'UnitsOptions' => {} }
    def start_operation(*) = nil
    def commit_operation = nil
    def abort_operation = nil
  end
end
load File.join(__dir__, '../../sketchup_extension/partition_forge/converter.rb')
model = Sketchup::Model.new
r = PartitionForge::Converter.import(model, ARGV[0])
out = r[:root].entities.items.flat_map { |f| f.entities.items.map { |g|
  { folder: f.name, name: g.name, volume_mm3: g.entities.volume * 25.4**3, at_mm: g.transformation.m[12, 3].map { |v| v * 25.4 } } } }
puts JSON.generate(open: r[:open], parts: out)
