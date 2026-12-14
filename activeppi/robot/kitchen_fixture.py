"""Scene assembly inside the sensor renderer, before any scan actions."""
from activeppi.paths import KITCHEN_SCENE


def setup_kitchen(env, *, origin=(0, 4.10, -1.10)):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    scene = KITCHEN_SCENE
    if not scene.is_file():
        raise FileNotFoundError(scene)
    env.world.stop()
    stage = env.stage
    for group in ('Room', 'WallFixtures', 'Lighting'):
        stage.GetPrimAtPath('/World/Workcell/'+group).SetActive(False)
    kitchen = UsdGeom.Xform.Define(stage,'/World/MobileAlohaKitchen')
    if not kitchen.GetPrim().GetReferences().AddReference(str(scene)):
        raise RuntimeError('Could not reference Mobile ALOHA kitchen')
    # Put the original workcell in the open aisle, keeping the controller's
    # calibrated base frame. The kitchen floor sits at base z=-1.10 m.
    kitchen.AddTranslateOp().Set(Gf.Vec3d(*origin))
    # Sensor fixture only. No light properties or transforms are exported to the scanner.
    kitchen.GetPrim().GetChild('CeilingLight').CreateAttribute(
        'visibleInPrimaryRay', Sdf.ValueTypeNames.Bool).Set(True)
    for name in ('PhysicsScene','Joints'):
        kitchen.GetPrim().GetChild(name).SetActive(False)
    for prim in Usd.PrimRange(kitchen.GetPrim()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
    env.reset()
