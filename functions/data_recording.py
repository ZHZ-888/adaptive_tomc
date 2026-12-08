import pandas as pd
import re
from collections import defaultdict

'''
ascending (asc) or 
descending (desc)
'''

class DataRecording:
    def __init__(self, traci, sim_step=0.1):
        self.traci = traci
        self.sim_step = sim_step
        self.ls_r_veh_net_his = [] # rv emerged; all ramp veh that have emerged
        self.ls_vehid_last_step = [] # vehid of last step
        self.ls_m_leader_his_asc = []
        self.ls_r_leader_his_asc = []
        lane_ids = set(self.traci.lane.getIDList())
        downstream_lane = 'inflow_merge2_0'
        if 'rp1_0' in lane_ids:
            self.ramp_stop_edge = 'rp1'
            downstream_lane = 'rp2_0'
        elif 'inflow_merge_0' in lane_ids:
            self.ramp_stop_edge = 'inflow_merge'
        else:
            self.ramp_stop_edge = 'ramp'
        self.ramp_stop_lane = f'{self.ramp_stop_edge}_0'
        self.length_ramp = self.traci.lane.getLength(self.ramp_stop_lane)
        if 'inflow_highway_0' in lane_ids:
            self.length_ih = self.traci.lane.getLength('inflow_highway_0')
        else:
            self.length_ih = self.traci.lane.getLength('upstream_0')

        self.ramp_distance_after_lane = {}
        signal_lane = ':ramp_signal_0_0'
        if downstream_lane in lane_ids and signal_lane in lane_ids:
            downstream_length = self.traci.lane.getLength(downstream_lane)
            junction_length = self.traci.lane.getLength(signal_lane)
            upstream_offset = junction_length + downstream_length
            self.ramp_distance_after_lane = {
                self.ramp_stop_lane: upstream_offset, signal_lane: downstream_length, downstream_lane: 0.0}
            self.length_ramp += upstream_offset

        self.dic_vid_groups = {} # ori: dic_vehinfo
        self.dic_leader_ptype = {} # platoon type => {avhid:"AHH", ...}
        self.dic_veh_hinfo = {}

        self.throughput_count = 0
        self.max_speed = 27.78  # 27.78 m/s => 100 km/h
        self.speed_level3 = None
        self.length_mcz = 800  # the length of merging control section
        self.length_pfz = int(self.length_ih - self.length_mcz)
        self.counted_vehicles = set()  # To record vehicles that have already been counted

        self.queue_log = [] # [[step, queue_length], []]
        self.dic_pos = {} # {id1: pos1, id2: pos2}
        self.dic_dis = {}
        self.dic_speed = {}
        self.dic_lane = {}
        self.dic_max_speed = {}
        self.ls_tail_ids = []
        self.dic_lane_length = {} # {lane_id: lane_length}; record lane_id and it's length, save traci calls

        # Phase 1 optimization caches
        self.dic_leader_gap = {}  # {follower_id: gap_to_leader} - pre-computed gaps
        self.ls_lane0_veh = []  # Vehicles on lane 0 (main lane 0)
        self.ls_lane1_veh = []  # Vehicles on lane 1 (main lane 1)

        self.dic_follower_state = {} # {follower_id: [state, leader_id]}
        self.dic_member_to_leader = {} # only for multi-lane; {follower_id: leader_id}

        self.ls_features = []
        self.ls_action_features = []
        self.leader_record_counter = defaultdict(int)
        self.action_leader_record_counter = defaultdict(int)
        self.dic_tail_arrived_ms = {}
        # {leader_id: [tail_id, actual_head_ts, actual_tail_ts]}
        self.dic_platoon_info = {} # {vid:[type, tail_id, length1, length2...]}
        self.ms_exit_speed = None # the last pass vehicle speed that detected by 'ms_exit' detector
        self.max_platoon_size = None

    def record_multi_lane_info(self):
        '''
        ms => on merging section
        m => from mainlane
        r => from ramp
        :param length_ms:
        :return:
        '''
        # tuple, all vehicles on simulation road on current step
        ls_vehid = self.traci.vehicle.getIDList()  # no order
        set_vehid = set(ls_vehid) # search set() is much quicker than list()
        set_r_leader_his = set(self.ls_r_leader_his_asc)
        set_m_leader_his = set(self.ls_m_leader_his_asc)
        self._build_step_cache(ls_vehid)

        # current leader on net from mainlane
        # m_leader on mainlane merging control section; self.ls_m_leader_his_asc, ls_ms_veh_up
        ls_m_leader_net_asc = [
            vid for vid in self.ls_m_leader_his_asc
            if vid in set_vehid]
        # current veh on mainlane (inflow_highway_0, ih)
        tup_ih_veh_up = self.traci.lane.getLastStepVehicleIDs('inflow_highway_0')
        tup_ih_veh_up_asc = self._sort_by_pos(tup_ih_veh_up)
        # current veh on merging section; length_ms=800, self.length_ih
        ls_ms_veh_up_asc = [
            vid for vid in tup_ih_veh_up_asc
            if self.dic_pos.get(vid, -1.0) >= self.length_ih - self.length_mcz]
        # current veh on platoon formation section
        ls_pf_veh_asc = [
            vid for vid in tup_ih_veh_up_asc
            if self.dic_pos.get(vid, -1.0) < self.length_ih - self.length_mcz]
        set_pf_veh = set(ls_pf_veh_asc)
        # leader on PFZ
        ls_pf_leader_asc = [
            vid for vid in self.ls_m_leader_his_asc
            if vid in set_pf_veh]

        ls_ms_leader_net_asc = [
            vid for vid in ls_m_leader_net_asc
            if vid not in ls_pf_leader_asc]
        # m leader Before merging
        ls_ms_leader_up_asc = [vid for vid in ls_ms_veh_up_asc if vid in set_m_leader_his]
        # ls_m_veh_net = [vid for vid in ls_vehid if 'm' in vid]
        ls_m_veh_net = [vid for vid in ls_vehid if vid.startswith('m')]
        ls_m_veh_net_asc = self._sort_by_departure_ts(ls_m_veh_net)

        # r, ramp
        ls_r_leader_net_asc = [vid for vid in self.ls_r_leader_his_asc
                               if vid in set_vehid]

        ls_r_veh_net = [vid for vid in ls_vehid if 'r' in vid]  # all ramp vid: [rav 120, rav 100, ravh 110]
        ls_r_veh_net = self._sort_by_departure_ts(ls_r_veh_net, reverse=True)
        ls_r_veh_net_asc = self._sort_by_departure_ts(ls_r_veh_net)

        # Keep stop candidates on the upstream segment and track the full ramp separately.
        ls_r_veh_up = list(self.traci.edge.getLastStepVehicleIDs(self.ramp_stop_edge))
        ls_r_veh_before_signal = self._sort_by_pos(ls_r_veh_up)
        if self.ramp_distance_after_lane:
            ramp_vehicle_ids = [
                vid for vid in ls_vehid if self.dic_lane[vid] in self.ramp_distance_after_lane]
            ls_r_veh_up_asc = sorted(ramp_vehicle_ids, key=self.dic_dis.__getitem__)
        else:
            ls_r_veh_up_asc = ls_r_veh_before_signal
        # list of rav leader (head) before merging
        ls_r_leader_up_asc = [vid for vid in self.ls_r_leader_his_asc
                              if vid in ls_r_veh_up_asc]
        # list of av before merging
        ls_r_av_up_asc = [vid for vid in ls_r_veh_before_signal if 'av' in vid]

        # leader before merging (mainline and ramp)
        ls_mr_leader_up = ls_ms_leader_up_asc + ls_r_leader_up_asc  # ls_mr_leader_up

        # info of last step
        ls_r_veh_net_last = [vid for vid in self.ls_vehid_last_step if 'r' in vid]  # ramp veh last step
        # ls_r_veh_net_last_asc = sorted(ls_r_veh_net_last, key=lambda x: int(''.join(filter(str.isdigit, x))))
        ls_r_veh_net_last_asc = self._sort_by_departure_ts(ls_r_veh_net_last)

        # Record historical vehicles that have ever appeared in the network (deduplicated)
        # Order of ls_*_veh_net_his is NOT used anywhere; it only serves as a unique container
        self.ls_r_veh_net_his.extend(ls_r_veh_net)
        self.ls_r_veh_net_his = list(dict.fromkeys(self.ls_r_veh_net_his))
        self.ls_r_leader_net_his_desc = self.ls_r_leader_his_asc[::-1]
        self.ls_m_leader_net_his_desc = self.ls_m_leader_his_asc[::-1]

        # update ls_vehid_last_step
        self.ls_vehid_last_step = ls_vehid

        # MULTI-LANE MERGING ROAD NETWORK (platoon formation control)
        # m, mainline (inflow_highway); A(0)
        ls_ihA = list(self.traci.lane.getLastStepVehicleIDs("inflow_highway_0"))  # inflow_highway lane A, all veh
        ls_ihA_asc = self._sort_by_pos(ls_ihA)
        ls_ihA_av_asc = [vid for vid in ls_ihA_asc if 'av' in vid]
        ls_ihA_hv_asc = [vid for vid in ls_ihA_asc if 'hv' in vid]
        ls_ihA_mcz_asc = [vid for vid in ls_ihA_asc
                        if self.dic_pos.get(vid, -1.0) > (self.length_ih - self.length_mcz)]
        ls_ihA_av_mcz_asc = [vid for vid in ls_ihA_av_asc
                            if self.dic_pos.get(vid, -1.0) > (self.length_ih - self.length_mcz)] # m => merging section

        if 'inflow_highway_1' in self.traci.lane.getIDList():
            ls_ihB = list(self.traci.lane.getLastStepVehicleIDs("inflow_highway_1"))
            ls_ihB_asc = self._sort_by_pos(ls_ihB)
            ls_ihB_av_asc = [vid for vid in ls_ihB_asc if 'av' in vid]
            ls_ihB_hv_asc = [vid for vid in ls_ihB_asc if 'hv' in vid]
            ls_ihAB_hv_asc = ls_ihA_hv_asc + ls_ihB_hv_asc
            ls_ihAB_av_asc = ls_ihA_av_asc + ls_ihB_av_asc
        else:
            ls_ihB_asc = []
            ls_ihB_av_asc = []
            ls_ihB_hv_asc = []
            ls_ihAB_hv_asc = []
            ls_ihAB_av_asc = []

        # veh on upstream_0(A) & upstream_1(B)
        if 'upstream_0' in self.traci.lane.getIDList():
            ls_upA = list(self.traci.lane.getLastStepVehicleIDs("upstream_0")) # vehicles on upstream; big=>small
            ls_upA_av = [vid for vid in ls_upA if 'av' in vid]
            ls_upA_hv = [vid for vid in ls_upA if 'hv' in vid] # decrease
            ls_upB = list(self.traci.lane.getLastStepVehicleIDs("upstream_1"))
            ls_upB_av = [vid for vid in ls_upB if 'av' in vid]
        else:
            ls_upA = []
            ls_upA_av = []
            ls_upA_hv = []
            ls_upB = []
            ls_upB_av = []

        # merging section
        if 'ms_0' in self.traci.lane.getIDList():
            ls_msA = list(self.traci.lane.getLastStepVehicleIDs("ms_0"))
            ls_msA_asc = self._sort_by_pos(ls_msA)
            ls_msA_hv_asc = [vid for vid in ls_msA_asc if 'hv' in vid]  # decrease
            ls_r_leader_msA_asc = [vid for vid in ls_msA_asc if vid in set_r_leader_his]
        else:
            ls_msA_asc = []
            ls_msA_av_asc = []
            ls_msA_hv_asc = []
            ls_r_leader_msA_asc = []

        if 'ms_1' in self.traci.lane.getIDList():
            ls_msB = list(self.traci.lane.getLastStepVehicleIDs("ms_1"))
            ls_msB_asc = self._sort_by_pos(ls_msB)
            ls_msB_av_asc = [vid for vid in ls_msB_asc if 'av' in vid]
            ls_msB_hv_asc = [vid for vid in ls_msB_asc if 'hv' in vid]  # decrease
        else:
            ls_msB_asc = []
            ls_msB_av_asc = []
            ls_msB_hv_asc = []

        if 'ms_2' in self.traci.lane.getIDList():
            ls_msC = list(self.traci.lane.getLastStepVehicleIDs("ms_2"))
            ls_msC_asc = self._sort_by_pos(ls_msC)
            ls_msC_av_asc = [vid for vid in ls_msC_asc if 'av' in vid]
            ls_msC_hv_asc = [vid for vid in ls_msC_asc if 'hv' in vid]  # decrease
        else:
            ls_msC_asc = []
            ls_msC_av_asc = []
            ls_msC_hv_asc = []
        ls_msBC_hv_asc = ls_msB_hv_asc + ls_msC_hv_asc

        # center lane (after merging)
        if 'center_0' in self.traci.lane.getIDList():
            ls_centerA = list(self.traci.lane.getLastStepVehicleIDs("center_0"))
            ls_centerA_asc = self._sort_by_pos(ls_centerA)
            ls_centerA_av_asc = [vid for vid in ls_centerA_asc if 'av' in vid]
            ls_centerA_hv_asc = [vid for vid in ls_centerA_asc if 'hv' in vid]  # decrease
        else:
            ls_centerA_asc = []
            ls_centerA_av_asc = []
            ls_centerA_hv_asc = []

        if 'center_1' in self.traci.lane.getIDList():
            ls_centerB = list(self.traci.lane.getLastStepVehicleIDs("center_1"))
            ls_center_B_asc = self._sort_by_pos(ls_centerB)
            ls_centerB_av_asc = [vid for vid in ls_center_B_asc if 'av' in vid]
            ls_centerB_hv_asc = [vid for vid in ls_center_B_asc if 'hv' in vid]  # decrease
        else:
            ls_centerB_asc = []
            ls_centerB_av_asc = []
            ls_centerB_hv_asc = []

        # update ls_vehid_last_step
        self.ls_vehid_last_step = ls_vehid

        # vehicle info in platoon formation section (PFZ)
        self.dic_vid_groups['ls_pf_veh_asc'] = ls_pf_veh_asc
        self.dic_vid_groups['ls_pf_leader_asc'] = ls_pf_leader_asc

        # vehicle info in merging control section (MCZ)
        self.dic_vid_groups['ls_vehid'] = ls_vehid
        self.dic_vid_groups['ls_m_leader_net_asc'] = ls_ms_leader_net_asc  # small => big
        self.dic_vid_groups['ls_m_leader_up_asc'] = ls_ms_leader_up_asc
        self.dic_vid_groups['ls_m_veh_up_asc'] = ls_ms_veh_up_asc
        self.dic_vid_groups['ls_m_veh_net'] = ls_m_veh_net
        self.dic_vid_groups['ls_m_veh_net_asc'] = ls_m_veh_net_asc

        self.dic_vid_groups['ls_r_veh_up_asc'] = ls_r_veh_up_asc
        self.dic_vid_groups['ls_r_av_up_asc'] = ls_r_av_up_asc
        self.dic_vid_groups['ls_r_leader_net_asc'] = ls_r_leader_net_asc
        self.dic_vid_groups['ls_r_leader_up_asc'] = ls_r_leader_up_asc
        self.dic_vid_groups['ls_r_veh_up'] = ls_r_veh_up  # upstream ramp segment
        self.dic_vid_groups['ls_r_veh_net'] = ls_r_veh_net
        self.dic_vid_groups['ls_r_veh_net_asc'] = ls_r_veh_net_asc
        self.dic_vid_groups['ls_r_veh_net_last_asc'] = ls_r_veh_net_last_asc
        # max => min (ls_mr_leader_up = ls_ms_leader_up+ls_r_leader_up)
        self.dic_vid_groups['ls_mr_leader_up'] = ls_mr_leader_up

        # veh on inflow_highway_0
        self.dic_vid_groups['ls_ihA_asc'] = ls_ihA_asc  # ascending
        self.dic_vid_groups['ls_ihA_av_asc'] = ls_ihA_av_asc
        self.dic_vid_groups['ls_ihA_hv_asc'] = ls_ihA_hv_asc
        self.dic_vid_groups['ls_ihA_mcz_asc'] = ls_ihA_mcz_asc
        self.dic_vid_groups['ls_ihA_av_mcz_asc'] = ls_ihA_av_mcz_asc  # ms => merging section
        self.dic_vid_groups['ls_ihB_asc'] = ls_ihB_asc
        self.dic_vid_groups['ls_ihB_av_asc'] = ls_ihB_av_asc # asc
        self.dic_vid_groups['ls_ihB_hv_asc'] = ls_ihB_hv_asc
        self.dic_vid_groups['ls_ihAB_av_asc'] = ls_ihAB_av_asc
        self.dic_vid_groups['ls_ihAB_hv_asc'] = ls_ihAB_hv_asc

        # veh on upstream_A and upstream_B
        self.dic_vid_groups['ls_upA'] = ls_upA
        self.dic_vid_groups['ls_upA_av'] = ls_upA_av
        self.dic_vid_groups['ls_upA_hv'] = ls_upA_hv
        self.dic_vid_groups['ls_upB'] = ls_upB
        self.dic_vid_groups['ls_upB_av'] = ls_upB_av

        # veh on weaving section (ms)
        self.dic_vid_groups['ls_msA_asc'] = ls_msA_asc
        self.dic_vid_groups['ls_r_leader_msA_asc'] = ls_r_leader_msA_asc
        self.dic_vid_groups['ls_msB_asc'] = ls_msB_asc
        self.dic_vid_groups['ls_msB_av_asc'] = ls_msB_av_asc
        self.dic_vid_groups['ls_msB_hv_asc'] = ls_msB_hv_asc
        self.dic_vid_groups['ls_msC_hv_asc'] = ls_msC_hv_asc
        self.dic_vid_groups['ls_msBC_hv_asc'] = ls_msBC_hv_asc

        # veh on center
        self.dic_vid_groups['ls_centerA_asc'] = ls_centerA_asc
        self.dic_vid_groups['ls_centerA_av_asc'] = ls_centerA_av_asc
        self.dic_vid_groups['ls_centerA_hv_asc'] = ls_centerA_hv_asc
        self.dic_vid_groups['ls_centerB_av_asc'] = ls_centerB_av_asc
        return self.dic_vid_groups

    def get_hv_leader(self, hv_id, m=True):
        '''
        find the leader of hv_id
        :param hv_id:
        :param m:
        :return:
        '''
        if hv_id == 'rhv1000':
            pass
        if hv_id in self.dic_member_to_leader:
            leader_id = self.dic_member_to_leader[hv_id]
            return leader_id
        if 'avh' in hv_id:
            leader_id = hv_id
        else:
            hv_time = self._get_vid_digit(hv_id)
            vid_digit = self._get_vid_digit
            if m:
                # max(iterable, key=func)
                leader_id = max((vid for vid in self.ls_m_leader_net_his_desc if vid_digit(vid) < hv_time),
                                key=vid_digit, default=None)
                if leader_id is None:
                    pass
            else:
                leader_id = max((vid for vid in self.ls_r_leader_net_his_desc if vid_digit(vid) < hv_time),
                                key=vid_digit, default=None)
        return leader_id

    def get_avhid_ptype(self, m_dpt_type=None, r_dpt_type=None):
        '''
         get av head id and it's platoon type

        :param m_dpt_type: {4: 'AHHHHHHHHH', 31: 'AHHHHHHHHHHH'}
        :param r_dpt_type:
        :return:  {'mavh40': 'AHHHHHHHHH', 'mavh310': 'AHHHHHHHHHHH', 'mavh580': 'AHHHHHHHH'}
        '''
        if m_dpt_type:
            for key, value in m_dpt_type.items():
                if isinstance(key, str):
                    self.dic_leader_ptype[key] = value
                else:
                    id1 = 'mavh' + str(key*10)
                    self.dic_leader_ptype[id1] = value
        if r_dpt_type:
            for key, value in r_dpt_type.items():
                id2 = 'ravh' + str(key*10)
                self.dic_leader_ptype[id2] = value
        return

    def record_throughput(self, st, vehicle_ids,
                          edge_id, warmup_time=0):
        '''
        record throughput
        :param  st: simulation time
                vehicle_ids:
                edge_id:
        :return:
        '''
        c_ts = self.traci.simulation.getTime()

        for vid in vehicle_ids:
            if (self.traci.vehicle.getRoadID(vid) == edge_id
                    and vid not in self.counted_vehicles):
                self.counted_vehicles.add(vid)

                if c_ts >= warmup_time:
                    self.throughput_count += 1
        effective_st = max(st - warmup_time, self.sim_step)
        return self.throughput_count * 3600 / effective_st

    def get_average_speed(self, step, vehicle_ids, jam_mode=None):
        """
        get average speed of all veh per seconds
        vehicle_ids: all vehicles in this step
        :return: speed_log
        """
        if len(vehicle_ids) > 0:
            total_speed = sum(self.dic_speed[vehID] for vehID in vehicle_ids)
            avg_speed = total_speed / len(vehicle_ids)
        else:
            avg_speed = None
        speed_log = [step, avg_speed, jam_mode]
        return speed_log

    def get_queue_length(self, step, ls_rvb_acc, ls_rdpt):
        '''
        sample once per second
        get queue length only employ during Jam Rule
        :return: number of vehicles in ramp queue (slow/no speed)
        
        step: 0.1 seconds
        r_dpt_type: Planned List of Ramp Vehicles to Generate (seconds)
        ravh_f: current first waited veh id

        '''
        if step % 10 == 0:
            if len(ls_rvb_acc) > 0:
                first_stop_veh = ls_rvb_acc[-1]
                first_stop_num = int(re.search(r'\d+', first_stop_veh).group())
                queue_length = sum(first_stop_num/10 <= x <= step/10 for x in ls_rdpt)
            else:
                queue_length = 0
            self.queue_log.append((step, queue_length))
        return self.queue_log

    def get_vid_states(self, vid):
        """
        get speed, lane, position, distance of this ID
        dis: distance to the end of the ramp approach, or to the end of the current lane elsewhere
        pos: distance to the start of lane
        """
        dic_vid_states = {'v': None, 'lane': None, 'pos': None, 'dis': None}
        if not vid:
            return dic_vid_states
        try:
            v = self.dic_speed.get(vid)  # cached
            lane_id = self.dic_lane.get(vid) # lane_id = self.traci.vehicle.getLaneID(vid)
            pos = round(self.dic_pos.get(vid, -1), 1)
            dis = self.dic_dis.get(vid)
            max_speed = self.dic_max_speed.get(vid)
        except Exception:
            return dic_vid_states
        dic_vid_states['v'] = v
        dic_vid_states['lane'] = lane_id
        dic_vid_states['pos'] = pos
        dic_vid_states['dis'] = dis
        dic_vid_states['max_speed'] = max_speed
        return dic_vid_states # v, lane, pos, dis

    def record_rf_at_features(self, leader_id, features, c_ts):
        '''
        record features
        two Random Forest model
        RF_ArrivalTime (RF_AT) & RF_FollowerStates (RF_FS)
        Returns

        features: [leader_id, record_index, prediction_ts
                    platoon_type, dis_to_pv, speed_leader, remain_dis_leader, m (1 or 0)]
        & targets
        -------
        '''
        self.leader_record_counter[leader_id] += 1
        record_index = self.leader_record_counter[leader_id]
        record = [leader_id, record_index, c_ts] + features
        self.ls_features.append(record)
        return self.ls_features

    def record_rf_action_features(
            self, leader_id, features, action_start_ts,
            est_head_dur, yield_dur,
            max_delta_t, yield_ratio, target_head_ts):
        """Record one feature row when a mainline yielding action starts."""
        self.action_leader_record_counter[leader_id] += 1
        record_index = self.action_leader_record_counter[leader_id]
        action_features = [
            est_head_dur, # free-flow
            yield_dur,
            max_delta_t,
            yield_ratio,
            target_head_ts]
        record = ([leader_id, record_index, action_start_ts]
                  + features + action_features)
        self.ls_action_features.append(record)
        return record

    def record_tail_arrival(self, step):
        """Record the first MS arrival of each platoon head and tail."""
        ls_vehid = self.dic_vid_groups['ls_vehid']
        for leader_id, platoon_info in self.dic_platoon_info.items():
            tail_id = platoon_info[0][1]
            head_or_tail_on_network = (
                leader_id in ls_vehid or tail_id in ls_vehid)
            if head_or_tail_on_network:
                self._record_rf_at_target(
                    step, leader_id, tail_id, ls_vehid)

    def _sort_by_pos(self, ls, ascending=True):
        if ascending: # departure time: small => big; pos: big => small
            ls_sorted = sorted(ls, key=lambda vid: self.dic_pos.get(vid, -1), reverse=True)
        else:
            ls_sorted = sorted(ls, key=lambda vid: self.dic_pos.get(vid, -1))
        return ls_sorted

    def _sort_by_departure_ts(self, vid, reverse=False):
        """
           Sort vehicle IDs by their numeric component (trailing departure ts).
           Default: Ascending order
        """
        return sorted(vid, key=self._get_vid_digit, reverse=reverse)

    def _record_rf_at_target(
            self, step, leader_id, tail_id, ls_vehid):
        """
        Record the first MS-arrival timestamps of a platoon head and tail.

        Format:
            {leader_id: [tail_id, actual_head_ts, actual_tail_ts]}
        """
        c_ts = round(step/10 + 0.1, 1) # getTime() = c_ts + 0.1
        arrival_record = self.dic_tail_arrived_ms.get(leader_id)

        if leader_id in ls_vehid:
            head_lane = self.get_vid_states(leader_id)['lane']
            if head_lane in ('ms_0', 'ms_1', 'ms_2') and (
                    arrival_record is None or arrival_record[1] is None):
                arrival_record = self.dic_tail_arrived_ms.setdefault(
                    leader_id, [tail_id, None, None])
                arrival_record[1] = c_ts

        if tail_id in ls_vehid:
            tail_lane = self.get_vid_states(tail_id)['lane']
            if tail_lane in ('ms_0', 'ms_1', 'ms_2') and (
                    arrival_record is None or arrival_record[2] is None):
                arrival_record = self.dic_tail_arrived_ms.setdefault(
                    leader_id, [tail_id, None, None])
                arrival_record[2] = c_ts

        return self.dic_tail_arrived_ms

    def _build_step_cache(self, ls_vehid):
        """
        Cache per-step TraCI queries to reduce IPC overhead.
        All vehicle on traffic network.

        - Build lane-specific vehicle lists
        - Note: Leader gaps are computed separately via update_leader_gap_cache()
        """
        # Clear previous cache
        self.dic_speed.clear()
        self.dic_lane.clear()
        self.dic_pos.clear()
        self.dic_dis.clear()
        self.dic_max_speed.clear() # max_speed of this vid
        self.ls_lane0_veh.clear()
        self.ls_lane1_veh.clear()

        # Cache basic vehicle properties
        for vid in ls_vehid:
            if 'av' in vid:
                max_speed = self.traci.vehicle.getMaxSpeed(vid)
                self.dic_max_speed[vid] = max_speed
            # These TraCI calls are expensive; cache them once per step.
            lane_id = self.traci.vehicle.getLaneID(vid)
            pos = self.traci.vehicle.getLanePosition(vid)
            lane_length = self.dic_lane_length.get(lane_id)

            if lane_length is None:
                lane_length = self.traci.lane.getLength(lane_id)
                self.dic_lane_length[lane_id] = lane_length

            self.dic_speed[vid] = self.traci.vehicle.getSpeed(vid)
            self.dic_lane[vid] = lane_id
            self.dic_pos[vid] = pos
            self.dic_dis[vid] = lane_length - pos + self.ramp_distance_after_lane.get(lane_id, 0.0)

            # Build lane-specific lists (Phase 1 optimization)
            if 'inflow_highway_0' in lane_id:
                self.ls_lane0_veh.append(vid)
            elif 'inflow_highway_1' in lane_id:
                self.ls_lane1_veh.append(vid)
        return

    def _get_vid_digit(self, vid):
        '''
        Return the trailing number from a vehicle ID string
        '''
        i = len(vid) - 1
        while i >= 0 and vid[i].isdigit():
            i -= 1
        return int(vid[i + 1:])




