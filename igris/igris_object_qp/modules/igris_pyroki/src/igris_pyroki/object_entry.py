"""Continuous object-QP entry from actual calibrated contact frames."""
import numpy as np
from igris_pyroki.bimanual_object import (
    palm_center_poses_wxyz_xyz,compose_pose_wxyz_xyz,invert_pose_wxyz_xyz,
    rotate_vector_wxyz,
)
from igris_pyroki.bimanual_object_runtime import (
    shortest_hemisphere_slerp_wxyz,tilt_contact_about_local_y,
)
from igris_pyroki.bimanual_movel_pyroki import spatial_rotation_error
from igris_pyroki.palm_alignment import _quaternion_from_matrix

def permitted_width_request(width,request,lower,upper):
    if (width>=upper and request>0.) or (width<=lower and request<0.):
        return 0.
    return float(request)

class ContactCapture:
    def __init__(self,hands,root_contacts):
        self.root_contacts=np.array(root_contacts,copy=True)
        palms=palm_center_poses_wxyz_xyz(hands,root_contacts)
        separation=palms[0,4:]-palms[1,4:]
        self.width=float(np.linalg.norm(separation))
        if not np.isfinite(self.width) or self.width<1e-5:
            raise ValueError("contact points too close to define an object axis")
        y=separation/self.width
        right_finger=rotate_vector_wxyz(palms[1,:4],[0.,0.,1.])
        x=right_finger-y*np.dot(right_finger,y)
        if np.linalg.norm(x)<1e-6:
            axis=np.eye(3)[np.argmin(abs(y))]
            x=axis-y*np.dot(axis,y)
        x/=np.linalg.norm(x)
        self.object_pose=np.r_[_quaternion_from_matrix(np.column_stack((x,y,np.cross(x,y)))),
                               (palms[0,4:]+palms[1,4:])/2.]
        inv=invert_pose_wxyz_xyz(self.object_pose)
        self.initial=np.stack([compose_pose_wxyz_xyz(inv,p) for p in palms])
        self.goal=self.initial.copy()
        for i,sign in enumerate((1.,-1.)):
            normal=np.array([0.,-sign,0.])
            finger=np.array([1.,0.,0.])
            nominal=np.r_[_quaternion_from_matrix(np.column_stack(
                (normal,np.cross(finger,normal),finger))),self.initial[i,4:]]
            self.goal[i]=tilt_contact_about_local_y(nominal)
        angle=max(np.linalg.norm(spatial_rotation_error(g[:4],p[:4]))
                  for g,p in zip(self.goal,self.initial))
        # Quintic easing has peak derivative 1.875. Bound reference rotation to 45 deg/s.
        self.duration_s=max(2.,1.875*angle/np.deg2rad(45.))

    def at(self,progress,width):
        if not np.isfinite([progress,width]).all() or not 0<=progress<=1 or width<=0:
            raise ValueError("invalid alignment progress or width")
        blend=10*progress**3-15*progress**4+6*progress**5
        sites=self.initial.copy()
        for i,sign in enumerate((1.,-1.)):
            sites[i,:4]=shortest_hemisphere_slerp_wxyz(
                self.initial[i,:4],self.goal[i,:4],blend)
            sites[i,4:]=[0.,sign*width/2.,0.]
        attachments=np.stack([compose_pose_wxyz_xyz(p,invert_pose_wxyz_xyz(offset))
                              for p,offset in zip(sites,self.root_contacts)])
        return sites,attachments
